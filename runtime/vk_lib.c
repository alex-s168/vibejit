/*
 * libvibejit_vk.so — Fast in-process Vulkan 1.3 Compute Runtime for Intel Arc B580 (Xe2 / Mesa ANV).
 *
 * Flat C ABI for Python ctypes (zero subprocess overhead, ReBAR zero-copy verify, batched async dispatch):
 *   int         vj_init(void);
 *   const char* vj_device_name(void);
 *   void*       vj_alloc(uint64_t size);
 *   void*       vj_offset(void* ptr, uint64_t size, uint64_t offset);
 *   uint64_t    vj_buf_size(void* ptr);
 *   void        vj_free(void* ptr);
 *   int         vj_copyin(void* ptr, const void* src, uint64_t size, uint64_t offset);
 *   int         vj_copyout(void* ptr, void* dst, uint64_t size, uint64_t offset);
 *   void*       vj_pipe_create(const void* spv, uint64_t spv_size, uint32_t nbufs, uint32_t push_size, uint32_t subgroup_size);
 *   void        vj_pipe_destroy(void* pipe);
 *   void        vj_sync(void);
 *   double      vj_dispatch(void* pipe, void** bufs, uint32_t nbufs, const void* push, uint32_t push_size,
 *                           uint32_t gx, uint32_t gy, uint32_t gz, int measure_gpu_ts);
 */
#define _POSIX_C_SOURCE 200809L
#include <vulkan/vulkan.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAX_BUFS 64
#define BATCH_MAX_DISPATCHES 128
#define BATCH_MAX_DESCS (BATCH_MAX_DISPATCHES * 16)

typedef struct {
    VkInstance inst;
    VkPhysicalDevice pd;
    VkDevice dev;
    VkQueue queue;
    uint32_t qf;
    int qf_is_compute_only;
    VkCommandPool cmd_pool;
    VkCommandBuffer cmd;        /* sync / measured single dispatch */
    VkCommandBuffer batch_cmd;  /* async batched compute dispatches */
    VkDescriptorPool batch_dpool;
    VkQueryPool qpool;
    VkPhysicalDeviceMemoryProperties mp;
    VkPhysicalDeviceProperties props;
    VkPhysicalDeviceSubgroupProperties sg_props;
    int ext_sg_ctrl;
    int ext_f16;
    int ext_coop;
    uint32_t coop_m;
    uint32_t coop_n;
    uint32_t coop_k;
    int batch_open;
    uint32_t batch_count;
    int ready;
} VJCtx;

typedef struct {
    VkBuffer buf;
    VkDeviceMemory mem;
    uint64_t size;
    uint64_t offset;
    void* mapped;
    int is_view;
} VJBuf;

typedef struct {
    VkShaderModule sm;
    VkDescriptorSetLayout dsl;
    VkPipelineLayout pl;
    VkPipeline pipe;
    VkDescriptorPool dpool;
    VkDescriptorSet ds;
    uint32_t nbufs;
    uint32_t push_size;
} VJPipe;

static VJCtx g_ctx = {0};

static int find_mem(uint32_t bits, VkMemoryPropertyFlags req) {
    for (uint32_t i = 0; i < g_ctx.mp.memoryTypeCount; i++) {
        if ((bits & (1u << i)) && ((g_ctx.mp.memoryTypes[i].propertyFlags & req) == req))
            return (int)i;
    }
    return -1;
}

static int has_ext(const VkExtensionProperties* exts, uint32_t n, const char* name) {
    for (uint32_t i = 0; i < n; i++)
        if (strcmp(exts[i].extensionName, name) == 0) return 1;
    return 0;
}

void vj_sync(void) {
    if (!g_ctx.ready || !g_ctx.batch_open) return;
    vkEndCommandBuffer(g_ctx.batch_cmd);
    VkSubmitInfo si = {
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .commandBufferCount = 1,
        .pCommandBuffers = &g_ctx.batch_cmd
    };
    vkQueueSubmit(g_ctx.queue, 1, &si, VK_NULL_HANDLE);
    vkQueueWaitIdle(g_ctx.queue);
    vkResetDescriptorPool(g_ctx.dev, g_ctx.batch_dpool, 0);
    g_ctx.batch_open = 0;
    g_ctx.batch_count = 0;
}

int vj_init(void) {
    if (g_ctx.ready) return 0;

    VkApplicationInfo app = {
        .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
        .pApplicationName = "vibejit-vk",
        .apiVersion = VK_API_VERSION_1_3
    };
    VkInstanceCreateInfo ici = {
        .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
        .pApplicationInfo = &app
    };
    if (vkCreateInstance(&ici, NULL, &g_ctx.inst) != VK_SUCCESS) return -1;

    uint32_t cnt = 0;
    vkEnumeratePhysicalDevices(g_ctx.inst, &cnt, NULL);
    if (cnt == 0) return -2;
    VkPhysicalDevice* pds = (VkPhysicalDevice*)malloc(cnt * sizeof(VkPhysicalDevice));
    vkEnumeratePhysicalDevices(g_ctx.inst, &cnt, pds);

    int best = -1;
    for (uint32_t i = 0; i < cnt; i++) {
        VkPhysicalDeviceProperties p;
        vkGetPhysicalDeviceProperties(pds[i], &p);
        int score = (p.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU ? 100
                   : (p.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU ? 50 : 10));
        if (score > best) { best = score; g_ctx.pd = pds[i]; }
    }
    free(pds);

    vkGetPhysicalDeviceProperties(g_ctx.pd, &g_ctx.props);
    g_ctx.sg_props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES;
    g_ctx.sg_props.pNext = NULL;
    VkPhysicalDeviceProperties2 props2 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
        .pNext = &g_ctx.sg_props
    };
    vkGetPhysicalDeviceProperties2(g_ctx.pd, &props2);
    vkGetPhysicalDeviceMemoryProperties(g_ctx.pd, &g_ctx.mp);

    uint32_t ec = 0;
    vkEnumerateDeviceExtensionProperties(g_ctx.pd, NULL, &ec, NULL);
    VkExtensionProperties* exts = (VkExtensionProperties*)malloc(ec * sizeof(*exts));
    vkEnumerateDeviceExtensionProperties(g_ctx.pd, NULL, &ec, exts);
    g_ctx.ext_sg_ctrl = has_ext(exts, ec, VK_EXT_SUBGROUP_SIZE_CONTROL_EXTENSION_NAME);
    int ext_f16 = has_ext(exts, ec, VK_KHR_SHADER_FLOAT16_INT8_EXTENSION_NAME);
    int ext_coop = has_ext(exts, ec, VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME);
    g_ctx.ext_f16 = ext_f16;
    g_ctx.ext_coop = ext_coop;
    g_ctx.coop_m = 0; g_ctx.coop_n = 0; g_ctx.coop_k = 0;
    if (ext_coop && ext_f16) {
        PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR fn_cm =
            (PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR)vkGetInstanceProcAddr(
                g_ctx.inst, "vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR");
        if (fn_cm) {
            uint32_t cmc = 0;
            fn_cm(g_ctx.pd, &cmc, NULL);
            if (cmc > 0) {
                VkCooperativeMatrixPropertiesKHR* cmp =
                    (VkCooperativeMatrixPropertiesKHR*)calloc(cmc, sizeof(*cmp));
                for (uint32_t i = 0; i < cmc; i++)
                    cmp[i].sType = VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR;
                fn_cm(g_ctx.pd, &cmc, cmp);
                for (uint32_t i = 0; i < cmc; i++) {
                    if (cmp[i].scope == VK_SCOPE_SUBGROUP_KHR &&
                        cmp[i].AType == VK_COMPONENT_TYPE_FLOAT16_KHR &&
                        cmp[i].BType == VK_COMPONENT_TYPE_FLOAT16_KHR &&
                        cmp[i].CType == VK_COMPONENT_TYPE_FLOAT32_KHR &&
                        cmp[i].ResultType == VK_COMPONENT_TYPE_FLOAT32_KHR) {
                        g_ctx.coop_m = cmp[i].MSize;
                        g_ctx.coop_n = cmp[i].NSize;
                        g_ctx.coop_k = cmp[i].KSize;
                        break;
                    }
                }
                free(cmp);
            }
        }
    }
    int ext_mm = has_ext(exts, ec, VK_KHR_VULKAN_MEMORY_MODEL_EXTENSION_NAME);
    int ext_sg_ext = has_ext(exts, ec, VK_KHR_SHADER_SUBGROUP_EXTENDED_TYPES_EXTENSION_NAME);
    free(exts);

    uint32_t qfc = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(g_ctx.pd, &qfc, NULL);
    VkQueueFamilyProperties* qfs = (VkQueueFamilyProperties*)malloc(qfc * sizeof(*qfs));
    vkGetPhysicalDeviceQueueFamilyProperties(g_ctx.pd, &qfc, qfs);
    /* Prefer dedicated async compute queue (COMPUTE without GRAPHICS, e.g. CCS / ACE),
     * with timestamp support so GPU profiling stays accurate without contending with the render queue! */
    g_ctx.qf = 0;
    g_ctx.qf_is_compute_only = 0;
    int found_qf = 0;
    for (uint32_t i = 0; i < qfc; i++) {
        VkQueueFlags fl = qfs[i].queueFlags;
        if ((fl & VK_QUEUE_COMPUTE_BIT) && !(fl & VK_QUEUE_GRAPHICS_BIT) && qfs[i].timestampValidBits > 0) {
            g_ctx.qf = i;
            g_ctx.qf_is_compute_only = 1;
            found_qf = 1;
            break;
        }
    }
    if (!found_qf) {
        for (uint32_t i = 0; i < qfc; i++) {
            VkQueueFlags fl = qfs[i].queueFlags;
            if ((fl & VK_QUEUE_COMPUTE_BIT) && !(fl & VK_QUEUE_GRAPHICS_BIT)) {
                g_ctx.qf = i;
                g_ctx.qf_is_compute_only = 1;
                found_qf = 1;
                break;
            }
        }
    }
    if (!found_qf) {
        for (uint32_t i = 0; i < qfc; i++) {
            if (qfs[i].queueFlags & VK_QUEUE_COMPUTE_BIT) {
                g_ctx.qf = i;
                g_ctx.qf_is_compute_only = 0;
                break;
            }
        }
    }
    free(qfs);

    const char* en_exts[8];
    uint32_t en_ec = 0;
    if (g_ctx.ext_sg_ctrl) en_exts[en_ec++] = VK_EXT_SUBGROUP_SIZE_CONTROL_EXTENSION_NAME;
    if (ext_f16) en_exts[en_ec++] = VK_KHR_SHADER_FLOAT16_INT8_EXTENSION_NAME;
    if (ext_sg_ext) en_exts[en_ec++] = VK_KHR_SHADER_SUBGROUP_EXTENDED_TYPES_EXTENSION_NAME;
    if (ext_mm) en_exts[en_ec++] = VK_KHR_VULKAN_MEMORY_MODEL_EXTENSION_NAME;
    if (ext_coop) en_exts[en_ec++] = VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME;

    VkPhysicalDeviceVulkan12Features f12 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
        .shaderFloat16 = ext_f16 ? VK_TRUE : VK_FALSE,
        .shaderInt8 = ext_f16 ? VK_TRUE : VK_FALSE,
        .shaderSubgroupExtendedTypes = ext_sg_ext ? VK_TRUE : VK_FALSE,
        .vulkanMemoryModel = ext_mm ? VK_TRUE : VK_FALSE,
        .vulkanMemoryModelDeviceScope = ext_mm ? VK_TRUE : VK_FALSE,
        .storageBuffer8BitAccess = ext_f16 ? VK_TRUE : VK_FALSE,
    };
    VkPhysicalDeviceVulkan13Features f13 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
        .pNext = &f12,
        .subgroupSizeControl = g_ctx.ext_sg_ctrl ? VK_TRUE : VK_FALSE,
        .computeFullSubgroups = g_ctx.ext_sg_ctrl ? VK_TRUE : VK_FALSE,
    };
    VkPhysicalDeviceCooperativeMatrixFeaturesKHR fcm = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR,
        .pNext = &f13,
        .cooperativeMatrix = ext_coop ? VK_TRUE : VK_FALSE,
    };

    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
        .queueFamilyIndex = g_ctx.qf,
        .queueCount = 1,
        .pQueuePriorities = &prio
    };
    VkDeviceCreateInfo dci = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
        .pNext = ext_coop ? (void*)&fcm : (void*)&f13,
        .queueCreateInfoCount = 1,
        .pQueueCreateInfos = &qci,
        .enabledExtensionCount = en_ec,
        .ppEnabledExtensionNames = en_exts
    };
    if (vkCreateDevice(g_ctx.pd, &dci, NULL, &g_ctx.dev) != VK_SUCCESS) return -3;
    vkGetDeviceQueue(g_ctx.dev, g_ctx.qf, 0, &g_ctx.queue);

    VkCommandPoolCreateInfo cpci = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
        .queueFamilyIndex = g_ctx.qf,
        .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT
    };
    if (vkCreateCommandPool(g_ctx.dev, &cpci, NULL, &g_ctx.cmd_pool) != VK_SUCCESS) return -4;

    VkCommandBuffer cbs[2];
    VkCommandBufferAllocateInfo cbai = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = g_ctx.cmd_pool,
        .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        .commandBufferCount = 2
    };
    if (vkAllocateCommandBuffers(g_ctx.dev, &cbai, cbs) != VK_SUCCESS) return -5;
    g_ctx.cmd = cbs[0];
    g_ctx.batch_cmd = cbs[1];

    VkDescriptorPoolSize bdps = { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, BATCH_MAX_DESCS };
    VkDescriptorPoolCreateInfo bdpci = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
        .maxSets = BATCH_MAX_DISPATCHES,
        .poolSizeCount = 1,
        .pPoolSizes = &bdps
    };
    if (vkCreateDescriptorPool(g_ctx.dev, &bdpci, NULL, &g_ctx.batch_dpool) != VK_SUCCESS) return -6;

    VkQueryPoolCreateInfo qpci = {
        .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
        .queryType = VK_QUERY_TYPE_TIMESTAMP,
        .queryCount = 2
    };
    if (vkCreateQueryPool(g_ctx.dev, &qpci, NULL, &g_ctx.qpool) != VK_SUCCESS) return -7;

    g_ctx.batch_open = 0;
    g_ctx.batch_count = 0;
    g_ctx.ready = 1;
    return 0;
}

const char* vj_device_name(void) {
    if (!g_ctx.ready && vj_init() != 0) return "unavailable";
    return g_ctx.props.deviceName;
}

uint32_t vj_vendor_id(void) {
    if (!g_ctx.ready && vj_init() != 0) return 0;
    return g_ctx.props.vendorID;
}

uint32_t vj_max_shared_mem(void) {
    if (!g_ctx.ready && vj_init() != 0) return 32768;
    return g_ctx.props.limits.maxComputeSharedMemorySize;
}

uint32_t vj_max_wg_invocations(void) {
    if (!g_ctx.ready && vj_init() != 0) return 256;
    return g_ctx.props.limits.maxComputeWorkGroupInvocations;
}

uint32_t vj_subgroup_size(void) {
    if (!g_ctx.ready && vj_init() != 0) return 32;
    return g_ctx.sg_props.subgroupSize ? g_ctx.sg_props.subgroupSize : 32;
}

int vj_has_sg_ctrl(void) {
    if (!g_ctx.ready && vj_init() != 0) return 0;
    return g_ctx.ext_sg_ctrl;
}

int vj_has_coop_matrix(void) {
    if (!g_ctx.ready && vj_init() != 0) return 0;
    return g_ctx.ext_coop;
}

int vj_has_fp16(void) {
    if (!g_ctx.ready && vj_init() != 0) return 0;
    return g_ctx.ext_f16;
}

uint32_t vj_coop_m(void) { if (!g_ctx.ready && vj_init() != 0) return 0; return g_ctx.coop_m; }
uint32_t vj_coop_n(void) { if (!g_ctx.ready && vj_init() != 0) return 0; return g_ctx.coop_n; }
uint32_t vj_coop_k(void) { if (!g_ctx.ready && vj_init() != 0) return 0; return g_ctx.coop_k; }
uint32_t vj_queue_family(void) { if (!g_ctx.ready && vj_init() != 0) return 0; return g_ctx.qf; }
int vj_queue_is_compute_only(void) { if (!g_ctx.ready && vj_init() != 0) return 0; return g_ctx.qf_is_compute_only; }

void* vj_alloc(uint64_t size) {
    if (!g_ctx.ready && vj_init() != 0) return NULL;
    if (size < 16) size = 16;
    VJBuf* b = (VJBuf*)calloc(1, sizeof(VJBuf));
    b->size = size;
    VkBufferCreateInfo bi = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .size = size,
        .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE
    };
    if (vkCreateBuffer(g_ctx.dev, &bi, NULL, &b->buf) != VK_SUCCESS) { free(b); return NULL; }
    VkMemoryRequirements mr;
    vkGetBufferMemoryRequirements(g_ctx.dev, b->buf, &mr);
    int mt = find_mem(mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    if (mt < 0) mt = find_mem(mr.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    if (mt < 0) { vkDestroyBuffer(g_ctx.dev, b->buf, NULL); free(b); return NULL; }
    VkMemoryAllocateInfo ai = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize = mr.size,
        .memoryTypeIndex = (uint32_t)mt
    };
    if (vkAllocateMemory(g_ctx.dev, &ai, NULL, &b->mem) != VK_SUCCESS) { vkDestroyBuffer(g_ctx.dev, b->buf, NULL); free(b); return NULL; }
    vkBindBufferMemory(g_ctx.dev, b->buf, b->mem, 0);
    vkMapMemory(g_ctx.dev, b->mem, 0, mr.size, 0, &b->mapped);
    return b;
}

void* vj_offset(void* ptr, uint64_t size, uint64_t offset) {
    VJBuf* base = (VJBuf*)ptr;
    if (!base) return NULL;
    VJBuf* v = (VJBuf*)calloc(1, sizeof(VJBuf));
    v->buf = base->buf;
    v->mem = base->mem;
    v->size = size;
    v->offset = base->offset + offset;
    v->mapped = base->mapped ? ((uint8_t*)base->mapped + offset) : NULL;
    v->is_view = 1;
    return v;
}

uint64_t vj_buf_size(void* ptr) {
    VJBuf* b = (VJBuf*)ptr;
    return b ? b->size : 0;
}

void vj_free(void* ptr) {
    if (!ptr) return;
    vj_sync();
    VJBuf* b = (VJBuf*)ptr;
    if (!b->is_view) {
        if (b->mapped) vkUnmapMemory(g_ctx.dev, b->mem);
        if (b->buf) vkDestroyBuffer(g_ctx.dev, b->buf, NULL);
        if (b->mem) vkFreeMemory(g_ctx.dev, b->mem, NULL);
    }
    free(b);
}

int vj_copyin(void* ptr, const void* src, uint64_t size, uint64_t offset) {
    vj_sync();
    VJBuf* b = (VJBuf*)ptr;
    if (!b || !b->mapped) return -1;
    memcpy((uint8_t*)b->mapped + offset, src, (size_t)size);
    return 0;
}

int vj_copyout(void* ptr, void* dst, uint64_t size, uint64_t offset) {
    vj_sync();
    VJBuf* b = (VJBuf*)ptr;
    if (!b || !b->mapped) return -1;
    memcpy(dst, (const uint8_t*)b->mapped + offset, (size_t)size);
    return 0;
}

void* vj_pipe_create(const void* spv, uint64_t spv_size, uint32_t nbufs, uint32_t push_size, uint32_t subgroup_size) {
    if (!g_ctx.ready && vj_init() != 0) return NULL;
    if (nbufs > MAX_BUFS) return NULL;
    VJPipe* p = (VJPipe*)calloc(1, sizeof(VJPipe));
    p->nbufs = nbufs;
    p->push_size = push_size;

    VkShaderModuleCreateInfo smci = {
        .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
        .codeSize = (size_t)spv_size,
        .pCode = (const uint32_t*)spv
    };
    if (vkCreateShaderModule(g_ctx.dev, &smci, NULL, &p->sm) != VK_SUCCESS) { free(p); return NULL; }

    VkDescriptorSetLayoutBinding bindings[MAX_BUFS];
    for (uint32_t i = 0; i < nbufs; i++) {
        bindings[i] = (VkDescriptorSetLayoutBinding){
            .binding = i,
            .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            .descriptorCount = 1,
            .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT
        };
    }
    VkDescriptorSetLayoutCreateInfo dslci = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .bindingCount = nbufs,
        .pBindings = bindings
    };
    if (vkCreateDescriptorSetLayout(g_ctx.dev, &dslci, NULL, &p->dsl) != VK_SUCCESS) {
        vkDestroyShaderModule(g_ctx.dev, p->sm, NULL);
        free(p);
        return NULL;
    }

    VkPushConstantRange pcr = { VK_SHADER_STAGE_COMPUTE_BIT, 0, push_size };
    VkPipelineLayoutCreateInfo plci = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .setLayoutCount = 1,
        .pSetLayouts = &p->dsl,
        .pushConstantRangeCount = push_size > 0 ? 1 : 0,
        .pPushConstantRanges = push_size > 0 ? &pcr : NULL
    };
    if (vkCreatePipelineLayout(g_ctx.dev, &plci, NULL, &p->pl) != VK_SUCCESS) {
        vkDestroyDescriptorSetLayout(g_ctx.dev, p->dsl, NULL);
        vkDestroyShaderModule(g_ctx.dev, p->sm, NULL);
        free(p);
        return NULL;
    }

    VkPipelineShaderStageRequiredSubgroupSizeCreateInfo rss = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO,
        .requiredSubgroupSize = subgroup_size
    };
    VkPipelineShaderStageCreateInfo ssci = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
        .pNext = (subgroup_size > 0 && g_ctx.ext_sg_ctrl) ? &rss : NULL,
        .stage = VK_SHADER_STAGE_COMPUTE_BIT,
        .module = p->sm,
        .pName = "main"
    };
    VkComputePipelineCreateInfo cpci = {
        .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        .stage = ssci,
        .layout = p->pl
    };
    if (vkCreateComputePipelines(g_ctx.dev, VK_NULL_HANDLE, 1, &cpci, NULL, &p->pipe) != VK_SUCCESS) {
        vkDestroyPipelineLayout(g_ctx.dev, p->pl, NULL);
        vkDestroyDescriptorSetLayout(g_ctx.dev, p->dsl, NULL);
        vkDestroyShaderModule(g_ctx.dev, p->sm, NULL);
        free(p);
        return NULL;
    }

    VkDescriptorPoolSize dps = { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nbufs > 0 ? nbufs : 1 };
    VkDescriptorPoolCreateInfo dpci = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
        .maxSets = 1,
        .poolSizeCount = 1,
        .pPoolSizes = &dps
    };
    vkCreateDescriptorPool(g_ctx.dev, &dpci, NULL, &p->dpool);
    VkDescriptorSetAllocateInfo dsai = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
        .descriptorPool = p->dpool,
        .descriptorSetCount = 1,
        .pSetLayouts = &p->dsl
    };
    vkAllocateDescriptorSets(g_ctx.dev, &dsai, &p->ds);
    return p;
}

void vj_pipe_destroy(void* ptr) {
    if (!ptr) return;
    vj_sync();
    VJPipe* p = (VJPipe*)ptr;
    if (p->dpool) vkDestroyDescriptorPool(g_ctx.dev, p->dpool, NULL);
    if (p->pipe) vkDestroyPipeline(g_ctx.dev, p->pipe, NULL);
    if (p->pl) vkDestroyPipelineLayout(g_ctx.dev, p->pl, NULL);
    if (p->dsl) vkDestroyDescriptorSetLayout(g_ctx.dev, p->dsl, NULL);
    if (p->sm) vkDestroyShaderModule(g_ctx.dev, p->sm, NULL);
    free(p);
}

static void update_desc_set(VkDescriptorSet ds, void** bufs, uint32_t nbufs) {
    VkDescriptorBufferInfo dbis[MAX_BUFS];
    VkWriteDescriptorSet writes[MAX_BUFS];
    for (uint32_t i = 0; i < nbufs; i++) {
        VJBuf* b = (VJBuf*)bufs[i];
        dbis[i] = (VkDescriptorBufferInfo){ b->buf, b->offset, b->size > 0 ? b->size : VK_WHOLE_SIZE };
        writes[i] = (VkWriteDescriptorSet){
            .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            .dstSet = ds,
            .dstBinding = i,
            .descriptorCount = 1,
            .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            .pBufferInfo = &dbis[i]
        };
    }
    if (nbufs > 0) vkUpdateDescriptorSets(g_ctx.dev, nbufs, writes, 0, NULL);
}

double vj_dispatch(void* pipe_ptr, void** bufs, uint32_t nbufs, const void* push, uint32_t push_size,
                   uint32_t gx, uint32_t gy, uint32_t gz, int measure_gpu_ts) {
    VJPipe* p = (VJPipe*)pipe_ptr;
    if (!p || !g_ctx.ready || nbufs > MAX_BUFS) return -1.0;

    if (!measure_gpu_ts) {
        /* Batched async compute dispatch: eliminates per-kernel vkQueueWaitIdle stalls */
        if (g_ctx.batch_open && g_ctx.batch_count >= BATCH_MAX_DISPATCHES) {
            vj_sync();
        }
        if (!g_ctx.batch_open) {
            vkResetCommandBuffer(g_ctx.batch_cmd, 0);
            VkCommandBufferBeginInfo bi = {
                .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
                .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT
            };
            vkBeginCommandBuffer(g_ctx.batch_cmd, &bi);
            g_ctx.batch_open = 1;
            g_ctx.batch_count = 0;
        }
        VkDescriptorSet ds = VK_NULL_HANDLE;
        if (nbufs > 0) {
            VkDescriptorSetAllocateInfo dsai = {
                .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
                .descriptorPool = g_ctx.batch_dpool,
                .descriptorSetCount = 1,
                .pSetLayouts = &p->dsl
            };
            if (vkAllocateDescriptorSets(g_ctx.dev, &dsai, &ds) != VK_SUCCESS) {
                vj_sync();
                return vj_dispatch(pipe_ptr, bufs, nbufs, push, push_size, gx, gy, gz, 0);
            }
            update_desc_set(ds, bufs, nbufs);
        }
        if (g_ctx.batch_count > 0) {
            VkMemoryBarrier mb = {
                .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
                .dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT
            };
            vkCmdPipelineBarrier(g_ctx.batch_cmd,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                0, 1, &mb, 0, NULL, 0, NULL);
        }
        vkCmdBindPipeline(g_ctx.batch_cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p->pipe);
        if (nbufs > 0) vkCmdBindDescriptorSets(g_ctx.batch_cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p->pl, 0, 1, &ds, 0, NULL);
        if (push_size > 0 && push) vkCmdPushConstants(g_ctx.batch_cmd, p->pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, push_size, push);
        vkCmdDispatch(g_ctx.batch_cmd, gx, gy, gz);
        g_ctx.batch_count++;
        return 0.0;
    }

    /* Synchronous GPU-timestamped dispatch (profiling / benchmarking / verification) */
    vj_sync();
    update_desc_set(p->ds, bufs, nbufs);

    vkResetCommandBuffer(g_ctx.cmd, 0);
    VkCommandBufferBeginInfo bi = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT
    };
    vkBeginCommandBuffer(g_ctx.cmd, &bi);
    vkCmdResetQueryPool(g_ctx.cmd, g_ctx.qpool, 0, 2);
    vkCmdWriteTimestamp(g_ctx.cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, g_ctx.qpool, 0);
    vkCmdBindPipeline(g_ctx.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p->pipe);
    if (nbufs > 0) vkCmdBindDescriptorSets(g_ctx.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p->pl, 0, 1, &p->ds, 0, NULL);
    if (push_size > 0 && push) vkCmdPushConstants(g_ctx.cmd, p->pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, push_size, push);
    vkCmdDispatch(g_ctx.cmd, gx, gy, gz);
    vkCmdWriteTimestamp(g_ctx.cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, g_ctx.qpool, 1);
    vkEndCommandBuffer(g_ctx.cmd);

    VkSubmitInfo si = {
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .commandBufferCount = 1,
        .pCommandBuffers = &g_ctx.cmd
    };
    if (vkQueueSubmit(g_ctx.queue, 1, &si, VK_NULL_HANDLE) != VK_SUCCESS) return -2.0;
    if (vkQueueWaitIdle(g_ctx.queue) != VK_SUCCESS) return -2.0;

    uint64_t ts[2] = {0, 0};
    if (vkGetQueryPoolResults(g_ctx.dev, g_ctx.qpool, 0, 2, sizeof(ts), ts, sizeof(uint64_t),
                              VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT) != VK_SUCCESS) return -2.0;
    double us = ((double)(ts[1] - ts[0]) * (double)g_ctx.props.limits.timestampPeriod) / 1e3; /* microseconds */
    return us > 0.0 ? us : 0.05;
}
