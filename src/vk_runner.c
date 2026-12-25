#define _POSIX_C_SOURCE 200809L
#include <vulkan/vulkan.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>

#define MAX_BINDINGS 8

static void die(const char *msg, VkResult r) {
    fprintf(stderr, "VK_ERROR: %s (code %d)\n", msg, (int)r);
    exit(1);
}

static uint8_t *read_file(const char *path, size_t *out_size) {
    FILE *f = fopen(path, "rb");
    if (!f) {
        fprintf(stderr, "Cannot open file: %s\n", path);
        exit(2);
    }
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    uint8_t *buf = (uint8_t *)malloc((size_t)sz);
    if (!buf) {
        fprintf(stderr, "OOM reading %s\n", path);
        exit(2);
    }
    size_t n = fread(buf, 1, (size_t)sz, f);
    fclose(f);
    if ((long)n != sz) {
        fprintf(stderr, "Short read on %s\n", path);
        exit(2);
    }
    *out_size = (size_t)sz;
    return buf;
}

static int find_mem_type(const VkPhysicalDeviceMemoryProperties *mp, uint32_t type_bits, VkMemoryPropertyFlags req) {
    for (uint32_t i = 0; i < mp->memoryTypeCount; i++) {
        if ((type_bits & (1u << i)) && ((mp->memoryTypes[i].propertyFlags & req) == req))
            return (int)i;
    }
    return -1;
}

typedef struct {
    VkBuffer buf;
    VkDeviceMemory mem;
    VkDeviceSize size;
} GpuBuf;

static GpuBuf create_buf(VkDevice dev, const VkPhysicalDeviceMemoryProperties *mp,
                         VkDeviceSize size, VkBufferUsageFlags usage,
                         VkMemoryPropertyFlags props, int fallback_host) {
    GpuBuf b = {0};
    b.size = size;
    VkBufferCreateInfo bi = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .size = size,
        .usage = usage,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE
    };
    VkResult r = vkCreateBuffer(dev, &bi, NULL, &b.buf);
    if (r != VK_SUCCESS) die("vkCreateBuffer", r);
    VkMemoryRequirements mr;
    vkGetBufferMemoryRequirements(dev, b.buf, &mr);
    int mt = find_mem_type(mp, mr.memoryTypeBits, props);
    if (mt < 0 && fallback_host) {
        mt = find_mem_type(mp, mr.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    }
    if (mt < 0) die("No matching memory type", VK_ERROR_OUT_OF_DEVICE_MEMORY);
    VkMemoryAllocateInfo ai = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize = mr.size,
        .memoryTypeIndex = (uint32_t)mt
    };
    r = vkAllocateMemory(dev, &ai, NULL, &b.mem);
    if (r != VK_SUCCESS) die("vkAllocateMemory", r);
    r = vkBindBufferMemory(dev, b.buf, b.mem, 0);
    if (r != VK_SUCCESS) die("vkBindBufferMemory", r);
    return b;
}

static void destroy_buf(VkDevice dev, GpuBuf *b) {
    if (b->buf) vkDestroyBuffer(dev, b->buf, NULL);
    if (b->mem) vkFreeMemory(dev, b->mem, NULL);
    b->buf = VK_NULL_HANDLE;
    b->mem = VK_NULL_HANDLE;
}

static int has_ext(const VkExtensionProperties *exts, uint32_t count, const char *name) {
    for (uint32_t i = 0; i < count; i++) {
        if (strcmp(exts[i].extensionName, name) == 0) return 1;
    }
    return 0;
}

static int cmp_double(const void *a, const void *b) {
    double da = *(const double *)a;
    double db = *(const double *)b;
    return (da > db) - (da < db);
}

static const char *comp_type_str(VkComponentTypeKHR t) {
    switch (t) {
        case VK_COMPONENT_TYPE_FLOAT16_KHR: return "fp16";
        case VK_COMPONENT_TYPE_FLOAT32_KHR: return "fp32";
        case VK_COMPONENT_TYPE_BFLOAT16_KHR: return "bf16";
        case VK_COMPONENT_TYPE_SINT8_KHR: return "i8";
        case VK_COMPONENT_TYPE_UINT8_KHR: return "u8";
        case VK_COMPONENT_TYPE_SINT32_KHR: return "i32";
        case VK_COMPONENT_TYPE_UINT32_KHR: return "u32";
        default: return "other";
    }
}

/*
 * Usage:
 *   vk_runner --probe
 *   vk_runner --spv <file.spv> --gx <x> --gy <y> --gz <z>
 *             --subgroup <0|16|32> --warmup <n> --iters <n>
 *             --push <hex_or_empty>
 *             --buf <size_bytes>:<in_path_or_->:<out_path_or_-> ...
 *
 * Emits a single JSON object on stdout with GPU timing statistics.
 */
int main(int argc, char **argv) {
    int mode_probe = 0;
    const char *spv_path = NULL;
    uint32_t gx = 1, gy = 1, gz = 1;
    uint32_t req_subgroup = 0;
    int warmup = 5, iters = 20;
    const char *push_hex = NULL;

    uint64_t buf_sizes[MAX_BINDINGS] = {0};
    const char *buf_in[MAX_BINDINGS] = {0};
    const char *buf_out[MAX_BINDINGS] = {0};
    int num_bufs = 0;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--probe") == 0) {
            mode_probe = 1;
        } else if (strcmp(argv[i], "--spv") == 0 && i + 1 < argc) {
            spv_path = argv[++i];
        } else if (strcmp(argv[i], "--gx") == 0 && i + 1 < argc) {
            gx = (uint32_t)strtoul(argv[++i], NULL, 10);
        } else if (strcmp(argv[i], "--gy") == 0 && i + 1 < argc) {
            gy = (uint32_t)strtoul(argv[++i], NULL, 10);
        } else if (strcmp(argv[i], "--gz") == 0 && i + 1 < argc) {
            gz = (uint32_t)strtoul(argv[++i], NULL, 10);
        } else if (strcmp(argv[i], "--subgroup") == 0 && i + 1 < argc) {
            req_subgroup = (uint32_t)strtoul(argv[++i], NULL, 10);
        } else if (strcmp(argv[i], "--warmup") == 0 && i + 1 < argc) {
            warmup = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--iters") == 0 && i + 1 < argc) {
            iters = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--push") == 0 && i + 1 < argc) {
            push_hex = argv[++i];
        } else if (strcmp(argv[i], "--buf") == 0 && i + 1 < argc) {
            if (num_bufs >= MAX_BINDINGS) die("Too many buffers", VK_ERROR_OUT_OF_HOST_MEMORY);
            char *spec = strdup(argv[++i]);
            char *c1 = strchr(spec, ':');
            if (!c1) die("Invalid --buf spec (expected size:in:out)", VK_ERROR_INITIALIZATION_FAILED);
            *c1 = '\0';
            char *c2 = strchr(c1 + 1, ':');
            if (!c2) die("Invalid --buf spec (expected size:in:out)", VK_ERROR_INITIALIZATION_FAILED);
            *c2 = '\0';
            buf_sizes[num_bufs] = strtoull(spec, NULL, 10);
            buf_in[num_bufs] = (strcmp(c1 + 1, "-") == 0 || c1[1] == '\0') ? NULL : strdup(c1 + 1);
            buf_out[num_bufs] = (strcmp(c2 + 1, "-") == 0 || c2[1] == '\0') ? NULL : strdup(c2 + 1);
            free(spec);
            num_bufs++;
        } else {
            fprintf(stderr, "Unknown arg: %s\n", argv[i]);
            return 2;
        }
    }

    VkApplicationInfo app = {
        .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
        .pApplicationName = "loopnest-xe2",
        .apiVersion = VK_API_VERSION_1_3
    };
    VkInstanceCreateInfo ici = {
        .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
        .pApplicationInfo = &app
    };
    VkInstance inst;
    VkResult r = vkCreateInstance(&ici, NULL, &inst);
    if (r != VK_SUCCESS) die("vkCreateInstance", r);

    uint32_t pd_count = 0;
    vkEnumeratePhysicalDevices(inst, &pd_count, NULL);
    if (pd_count == 0) die("No Vulkan devices", VK_ERROR_INITIALIZATION_FAILED);
    VkPhysicalDevice *pds = (VkPhysicalDevice *)malloc(pd_count * sizeof(VkPhysicalDevice));
    vkEnumeratePhysicalDevices(inst, &pd_count, pds);

    VkPhysicalDevice pd = pds[0];
    int best_score = -1;
    for (uint32_t i = 0; i < pd_count; i++) {
        VkPhysicalDeviceProperties p;
        vkGetPhysicalDeviceProperties(pds[i], &p);
        int score = 0;
        if (p.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) score += 100;
        if (p.vendorID == 0x8086) score += 50; // Prefer Intel Arc B580 (Xe2)
        if (score > best_score) {
            best_score = score;
            pd = pds[i];
        }
    }
    free(pds);

    VkPhysicalDeviceProperties props;
    vkGetPhysicalDeviceProperties(pd, &props);

    VkPhysicalDeviceSubgroupSizeControlProperties sg_props = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES
    };
    VkPhysicalDeviceDriverProperties drv_props = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES,
        .pNext = &sg_props
    };
    VkPhysicalDeviceSubgroupProperties base_sg_props = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES,
        .pNext = &drv_props
    };
    VkPhysicalDeviceProperties2 props2 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
        .pNext = &base_sg_props
    };
    vkGetPhysicalDeviceProperties2(pd, &props2);

    uint32_t ext_count = 0;
    vkEnumerateDeviceExtensionProperties(pd, NULL, &ext_count, NULL);
    VkExtensionProperties *exts = (VkExtensionProperties *)malloc(ext_count * sizeof(VkExtensionProperties));
    vkEnumerateDeviceExtensionProperties(pd, NULL, &ext_count, exts);

    int ext_sg_ctrl = has_ext(exts, ext_count, VK_EXT_SUBGROUP_SIZE_CONTROL_EXTENSION_NAME);
    int ext_f16_i8 = has_ext(exts, ext_count, VK_KHR_SHADER_FLOAT16_INT8_EXTENSION_NAME);
    int ext_bf16 = has_ext(exts, ext_count, "VK_KHR_shader_bfloat16");
    int ext_coop = has_ext(exts, ext_count, VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME);
    int ext_sg_ext = has_ext(exts, ext_count, VK_KHR_SHADER_SUBGROUP_EXTENDED_TYPES_EXTENSION_NAME);
    int ext_sg_rot = has_ext(exts, ext_count, "VK_KHR_shader_subgroup_rotate");
    int ext_mem_model = has_ext(exts, ext_count, VK_KHR_VULKAN_MEMORY_MODEL_EXTENSION_NAME);
    free(exts);

    VkPhysicalDeviceMemoryProperties mp;
    vkGetPhysicalDeviceMemoryProperties(pd, &mp);
    uint64_t vram_bytes = 0;
    for (uint32_t i = 0; i < mp.memoryHeapCount; i++) {
        if (mp.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) {
            if (mp.memoryHeaps[i].size > vram_bytes) vram_bytes = mp.memoryHeaps[i].size;
        }
    }

    if (mode_probe) {
        printf("{\n");
        printf("  \"deviceName\": \"%s\",\n", props.deviceName);
        printf("  \"vendorID\": \"0x%04x\",\n", props.vendorID);
        printf("  \"deviceID\": \"0x%04x\",\n", props.deviceID);
        printf("  \"driverInfo\": \"%s\",\n", drv_props.driverInfo);
        printf("  \"vramMiB\": %llu,\n", (unsigned long long)(vram_bytes / (1024 * 1024)));
        printf("  \"timestampPeriodNs\": %.4f,\n", props.limits.timestampPeriod);
        printf("  \"maxComputeSharedMemorySize\": %u,\n", props.limits.maxComputeSharedMemorySize);
        printf("  \"maxComputeWorkGroupInvocations\": %u,\n", props.limits.maxComputeWorkGroupInvocations);
        printf("  \"subgroupSize\": %u,\n", base_sg_props.subgroupSize);
        printf("  \"minSubgroupSize\": %u,\n", sg_props.minSubgroupSize);
        printf("  \"maxSubgroupSize\": %u,\n", sg_props.maxSubgroupSize);
        printf("  \"extensions\": {\n");
        printf("    \"subgroup_size_control\": %s,\n", ext_sg_ctrl ? "true" : "false");
        printf("    \"float16_int8\": %s,\n", ext_f16_i8 ? "true" : "false");
        printf("    \"bfloat16\": %s,\n", ext_bf16 ? "true" : "false");
        printf("    \"cooperative_matrix\": %s,\n", ext_coop ? "true" : "false");
        printf("    \"subgroup_extended_types\": %s,\n", ext_sg_ext ? "true" : "false");
        printf("    \"subgroup_rotate\": %s,\n", ext_sg_rot ? "true" : "false");
        printf("    \"vulkan_memory_model\": %s\n", ext_mem_model ? "true" : "false");
        printf("  },\n");
        printf("  \"cooperativeMatrixShapes\": [");
        if (ext_coop) {
            PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR fn =
                (PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR)vkGetInstanceProcAddr(
                    inst, "vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR");
            if (fn) {
                uint32_t cnt = 0;
                fn(pd, &cnt, NULL);
                if (cnt > 0) {
                    VkCooperativeMatrixPropertiesKHR *cm =
                        (VkCooperativeMatrixPropertiesKHR *)calloc(cnt, sizeof(*cm));
                    for (uint32_t i = 0; i < cnt; i++) cm[i].sType = VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR;
                    fn(pd, &cnt, cm);
                    for (uint32_t i = 0; i < cnt; i++) {
                        if (i > 0) printf(", ");
                        printf("{\"M\":%u,\"N\":%u,\"K\":%u,\"A\":\"%s\",\"B\":\"%s\",\"C\":\"%s\",\"R\":\"%s\",\"scope\":%u}",
                               cm[i].MSize, cm[i].NSize, cm[i].KSize,
                               comp_type_str(cm[i].AType), comp_type_str(cm[i].BType),
                               comp_type_str(cm[i].CType), comp_type_str(cm[i].ResultType),
                               (unsigned)cm[i].scope);
                    }
                    free(cm);
                }
            }
        }
        printf("]\n}\n");
        vkDestroyInstance(inst, NULL);
        return 0;
    }

    if (!spv_path) {
        fprintf(stderr, "Missing --spv\n");
        return 2;
    }

    uint32_t qf_count = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(pd, &qf_count, NULL);
    VkQueueFamilyProperties *qfs = (VkQueueFamilyProperties *)malloc(qf_count * sizeof(*qfs));
    vkGetPhysicalDeviceQueueFamilyProperties(pd, &qf_count, qfs);
    int qf_idx = -1;
    for (uint32_t i = 0; i < qf_count; i++) {
        if (qfs[i].queueFlags & VK_QUEUE_COMPUTE_BIT) {
            qf_idx = (int)i;
            break;
        }
    }
    free(qfs);
    if (qf_idx < 0) die("No compute queue family", VK_ERROR_INITIALIZATION_FAILED);

    const char *en_exts[8];
    uint32_t en_ext_count = 0;
    if (ext_sg_ctrl) en_exts[en_ext_count++] = VK_EXT_SUBGROUP_SIZE_CONTROL_EXTENSION_NAME;
    if (ext_f16_i8) en_exts[en_ext_count++] = VK_KHR_SHADER_FLOAT16_INT8_EXTENSION_NAME;
    if (ext_sg_ext) en_exts[en_ext_count++] = VK_KHR_SHADER_SUBGROUP_EXTENDED_TYPES_EXTENSION_NAME;
    if (ext_mem_model) en_exts[en_ext_count++] = VK_KHR_VULKAN_MEMORY_MODEL_EXTENSION_NAME;
    if (ext_coop) en_exts[en_ext_count++] = VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME;

    VkPhysicalDeviceVulkan12Features feat12 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
        .shaderFloat16 = ext_f16_i8 ? VK_TRUE : VK_FALSE,
        .shaderInt8 = ext_f16_i8 ? VK_TRUE : VK_FALSE,
        .shaderSubgroupExtendedTypes = ext_sg_ext ? VK_TRUE : VK_FALSE,
        .vulkanMemoryModel = ext_mem_model ? VK_TRUE : VK_FALSE,
        .vulkanMemoryModelDeviceScope = ext_mem_model ? VK_TRUE : VK_FALSE,
        .storageBuffer8BitAccess = ext_f16_i8 ? VK_TRUE : VK_FALSE,
        .uniformAndStorageBuffer8BitAccess = ext_f16_i8 ? VK_TRUE : VK_FALSE,
    };
    VkPhysicalDeviceVulkan13Features feat13 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
        .pNext = &feat12,
        .subgroupSizeControl = ext_sg_ctrl ? VK_TRUE : VK_FALSE,
        .computeFullSubgroups = ext_sg_ctrl ? VK_TRUE : VK_FALSE,
    };
    VkPhysicalDeviceCooperativeMatrixFeaturesKHR feat_coop = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR,
        .pNext = &feat13,
        .cooperativeMatrix = ext_coop ? VK_TRUE : VK_FALSE,
    };

    float qprio = 1.0f;
    VkDeviceQueueCreateInfo qci = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
        .queueFamilyIndex = (uint32_t)qf_idx,
        .queueCount = 1,
        .pQueuePriorities = &qprio
    };
    VkDeviceCreateInfo dci = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
        .pNext = ext_coop ? (void *)&feat_coop : (void *)&feat13,
        .queueCreateInfoCount = 1,
        .pQueueCreateInfos = &qci,
        .enabledExtensionCount = en_ext_count,
        .ppEnabledExtensionNames = en_exts
    };
    VkDevice dev;
    r = vkCreateDevice(pd, &dci, NULL, &dev);
    if (r != VK_SUCCESS) die("vkCreateDevice", r);

    VkQueue queue;
    vkGetDeviceQueue(dev, (uint32_t)qf_idx, 0, &queue);

    // Load SPIR-V
    size_t spv_size = 0;
    uint8_t *spv = read_file(spv_path, &spv_size);
    VkShaderModuleCreateInfo smci = {
        .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
        .codeSize = spv_size,
        .pCode = (const uint32_t *)spv
    };
    VkShaderModule sm;
    r = vkCreateShaderModule(dev, &smci, NULL, &sm);
    free(spv);
    if (r != VK_SUCCESS) die("vkCreateShaderModule", r);

    // Descriptor set layout
    VkDescriptorSetLayoutBinding bindings[MAX_BINDINGS];
    for (int i = 0; i < num_bufs; i++) {
        bindings[i] = (VkDescriptorSetLayoutBinding){
            .binding = (uint32_t)i,
            .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            .descriptorCount = 1,
            .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT
        };
    }
    VkDescriptorSetLayoutCreateInfo dslci = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .bindingCount = (uint32_t)num_bufs,
        .pBindings = bindings
    };
    VkDescriptorSetLayout dsl;
    r = vkCreateDescriptorSetLayout(dev, &dslci, NULL, &dsl);
    if (r != VK_SUCCESS) die("vkCreateDescriptorSetLayout", r);

    // Push constants
    uint8_t push_bytes[256] = {0};
    uint32_t push_len = 0;
    if (push_hex && strlen(push_hex) > 0) {
        size_t slen = strlen(push_hex);
        push_len = (uint32_t)(slen / 2);
        if (push_len > 256) push_len = 256;
        for (uint32_t i = 0; i < push_len; i++) {
            unsigned int v = 0;
            sscanf(push_hex + 2 * i, "%02x", &v);
            push_bytes[i] = (uint8_t)v;
        }
    }
    VkPushConstantRange pcr = {
        .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
        .offset = 0,
        .size = push_len
    };
    VkPipelineLayoutCreateInfo plci = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .setLayoutCount = 1,
        .pSetLayouts = &dsl,
        .pushConstantRangeCount = push_len > 0 ? 1 : 0,
        .pPushConstantRanges = push_len > 0 ? &pcr : NULL
    };
    VkPipelineLayout pl;
    r = vkCreatePipelineLayout(dev, &plci, NULL, &pl);
    if (r != VK_SUCCESS) die("vkCreatePipelineLayout", r);

    VkPipelineShaderStageRequiredSubgroupSizeCreateInfo rss = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO,
        .requiredSubgroupSize = req_subgroup
    };
    VkPipelineShaderStageCreateInfo ssci = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
        .pNext = (req_subgroup > 0 && ext_sg_ctrl) ? &rss : NULL,
        .stage = VK_SHADER_STAGE_COMPUTE_BIT,
        .module = sm,
        .pName = "main"
    };
    VkComputePipelineCreateInfo cpci = {
        .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        .stage = ssci,
        .layout = pl
    };
    VkPipeline pipe;
    r = vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cpci, NULL, &pipe);
    if (r != VK_SUCCESS) die("vkCreateComputePipelines", r);

    // Command pool & buffer
    VkCommandPoolCreateInfo cmpci = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
        .queueFamilyIndex = (uint32_t)qf_idx,
        .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT
    };
    VkCommandPool pool;
    r = vkCreateCommandPool(dev, &cmpci, NULL, &pool);
    if (r != VK_SUCCESS) die("vkCreateCommandPool", r);

    VkCommandBufferAllocateInfo cbai = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = pool,
        .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        .commandBufferCount = 1
    };
    VkCommandBuffer cb;
    r = vkAllocateCommandBuffers(dev, &cbai, &cb);
    if (r != VK_SUCCESS) die("vkAllocateCommandBuffers", r);

    // Allocate device-local + staging buffers
    GpuBuf dev_bufs[MAX_BINDINGS] = {0};
    GpuBuf stg_bufs[MAX_BINDINGS] = {0};
    for (int i = 0; i < num_bufs; i++) {
        VkDeviceSize sz = buf_sizes[i] > 0 ? buf_sizes[i] : 16;
        dev_bufs[i] = create_buf(dev, &mp, sz,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 1);
        if (buf_in[i] || buf_out[i]) {
            stg_bufs[i] = create_buf(dev, &mp, sz,
                VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, 0);
        }
        if (buf_in[i]) {
            size_t fsz = 0;
            uint8_t *data = read_file(buf_in[i], &fsz);
            void *p = NULL;
            vkMapMemory(dev, stg_bufs[i].mem, 0, sz, 0, &p);
            size_t csz = fsz < sz ? fsz : (size_t)sz;
            memcpy(p, data, csz);
            if (csz < sz) memset((uint8_t *)p + csz, 0, (size_t)sz - csz);
            vkUnmapMemory(dev, stg_bufs[i].mem);
            free(data);
        }
    }

    // Copy input staging -> device-local
    VkCommandBufferBeginInfo bi = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT
    };
    vkBeginCommandBuffer(cb, &bi);
    for (int i = 0; i < num_bufs; i++) {
        if (buf_in[i]) {
            VkBufferCopy cp = {0, 0, buf_sizes[i]};
            vkCmdCopyBuffer(cb, stg_bufs[i].buf, dev_bufs[i].buf, 1, &cp);
        } else {
            vkCmdFillBuffer(cb, dev_bufs[i].buf, 0, VK_WHOLE_SIZE, 0);
        }
    }
    vkEndCommandBuffer(cb);
    VkSubmitInfo si = {
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .commandBufferCount = 1,
        .pCommandBuffers = &cb
    };
    vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE);
    vkQueueWaitIdle(queue);

    // Descriptor pool & set
    VkDescriptorPoolSize dps = {
        .type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
        .descriptorCount = num_bufs > 0 ? (uint32_t)num_bufs : 1
    };
    VkDescriptorPoolCreateInfo dpci = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
        .maxSets = 1,
        .poolSizeCount = 1,
        .pPoolSizes = &dps
    };
    VkDescriptorPool dpool;
    r = vkCreateDescriptorPool(dev, &dpci, NULL, &dpool);
    if (r != VK_SUCCESS) die("vkCreateDescriptorPool", r);

    VkDescriptorSetAllocateInfo dsai = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
        .descriptorPool = dpool,
        .descriptorSetCount = 1,
        .pSetLayouts = &dsl
    };
    VkDescriptorSet ds;
    r = vkAllocateDescriptorSets(dev, &dsai, &ds);
    if (r != VK_SUCCESS) die("vkAllocateDescriptorSets", r);

    VkDescriptorBufferInfo dbis[MAX_BINDINGS];
    VkWriteDescriptorSet writes[MAX_BINDINGS];
    for (int i = 0; i < num_bufs; i++) {
        dbis[i] = (VkDescriptorBufferInfo){dev_bufs[i].buf, 0, VK_WHOLE_SIZE};
        writes[i] = (VkWriteDescriptorSet){
            .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            .dstSet = ds,
            .dstBinding = (uint32_t)i,
            .descriptorCount = 1,
            .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            .pBufferInfo = &dbis[i]
        };
    }
    if (num_bufs > 0) vkUpdateDescriptorSets(dev, (uint32_t)num_bufs, writes, 0, NULL);

    // Query pool for GPU timestamps
    VkQueryPoolCreateInfo qpci = {
        .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
        .queryType = VK_QUERY_TYPE_TIMESTAMP,
        .queryCount = 2
    };
    VkQueryPool qpool;
    r = vkCreateQueryPool(dev, &qpci, NULL, &qpool);
    if (r != VK_SUCCESS) die("vkCreateQueryPool", r);

    // Warmup
    for (int w = 0; w < warmup; w++) {
        vkResetCommandBuffer(cb, 0);
        vkBeginCommandBuffer(cb, &bi);
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
        if (num_bufs > 0) vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &ds, 0, NULL);
        if (push_len > 0) vkCmdPushConstants(cb, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, push_len, push_bytes);
        vkCmdDispatch(cb, gx, gy, gz);
        vkEndCommandBuffer(cb);
        vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE);
        vkQueueWaitIdle(queue);
    }

    // Timed iterations using real hardware GPU timestamps
    double *times_ms = (double *)calloc((size_t)(iters > 0 ? iters : 1), sizeof(double));
    for (int it = 0; it < iters; it++) {
        vkResetCommandBuffer(cb, 0);
        vkBeginCommandBuffer(cb, &bi);
        vkCmdResetQueryPool(cb, qpool, 0, 2);
        vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, qpool, 0);
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
        if (num_bufs > 0) vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &ds, 0, NULL);
        if (push_len > 0) vkCmdPushConstants(cb, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, push_len, push_bytes);
        vkCmdDispatch(cb, gx, gy, gz);
        vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qpool, 1);
        vkEndCommandBuffer(cb);
        vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE);
        vkQueueWaitIdle(queue);

        uint64_t ts[2] = {0, 0};
        vkGetQueryPoolResults(dev, qpool, 0, 2, sizeof(ts), ts, sizeof(uint64_t),
                              VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
        double ns = (double)(ts[1] - ts[0]) * (double)props.limits.timestampPeriod;
        times_ms[it] = ns / 1e6;
    }

    // Readback outputs
    for (int i = 0; i < num_bufs; i++) {
        if (buf_out[i]) {
            vkResetCommandBuffer(cb, 0);
            vkBeginCommandBuffer(cb, &bi);
            VkBufferCopy cp = {0, 0, buf_sizes[i]};
            vkCmdCopyBuffer(cb, dev_bufs[i].buf, stg_bufs[i].buf, 1, &cp);
            vkEndCommandBuffer(cb);
            vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE);
            vkQueueWaitIdle(queue);

            void *p = NULL;
            vkMapMemory(dev, stg_bufs[i].mem, 0, buf_sizes[i], 0, &p);
            FILE *f = fopen(buf_out[i], "wb");
            if (!f) die("fopen output", VK_ERROR_INITIALIZATION_FAILED);
            fwrite(p, 1, (size_t)buf_sizes[i], f);
            fclose(f);
            vkUnmapMemory(dev, stg_bufs[i].mem);
        }
    }

    qsort(times_ms, (size_t)iters, sizeof(double), cmp_double);
    double min_ms = iters > 0 ? times_ms[0] : 0.0;
    double med_ms = iters > 0 ? times_ms[iters / 2] : 0.0;
    double p95_ms = iters > 0 ? times_ms[(int)(iters * 0.95) < iters ? (int)(iters * 0.95) : iters - 1] : 0.0;
    double sum_ms = 0.0;
    for (int i = 0; i < iters; i++) sum_ms += times_ms[i];
    double avg_ms = iters > 0 ? sum_ms / (double)iters : 0.0;
    free(times_ms);

    printf("{\"ok\":true,\"device\":\"%s\",\"subgroup_requested\":%u,\"min_ms\":%.6f,\"median_ms\":%.6f,\"mean_ms\":%.6f,\"p95_ms\":%.6f,\"iters\":%d}\n",
           props.deviceName, req_subgroup, min_ms, med_ms, avg_ms, p95_ms, iters);

    vkDestroyQueryPool(dev, qpool, NULL);
    vkDestroyDescriptorPool(dev, dpool, NULL);
    for (int i = 0; i < num_bufs; i++) {
        destroy_buf(dev, &dev_bufs[i]);
        destroy_buf(dev, &stg_bufs[i]);
    }
    vkDestroyCommandPool(dev, pool, NULL);
    vkDestroyPipeline(dev, pipe, NULL);
    vkDestroyPipelineLayout(dev, pl, NULL);
    vkDestroyDescriptorSetLayout(dev, dsl, NULL);
    vkDestroyShaderModule(dev, sm, NULL);
    vkDestroyDevice(dev, NULL);
    vkDestroyInstance(inst, NULL);
    return 0;
}
