#pragma once
#include "fastllm.h"
#include "utils/utils.h"
#include <cstdlib>

namespace fastllm {
    CPUInstructInfo *GetCPUInstructInfo();
    class VerifyPipeline;
    int SelectNumasMoeBalancedColumnsPerTask(int columns, int experts, int workers, int preferredColumns);
    int SelectNumasMoeGroupedColumnsPerTask(int columns, int experts, int workers, int alignment = 32);
    int Block32ColumnsPerTask(int gateBlock);
    bool FitsVerifyPipeline(int shards, size_t experts);

    struct NumasMoeGroupedGemmExpert {
        int expert;
        int rowOffset;
        int rows;
    };

    struct NumasMoeGemmQueueContext {
        const std::vector<std::pair<int, float>> *experts;
        const std::vector<int> *expertOrder;
        const std::vector<NumasMoeGroupedGemmExpert>
            *groupedExperts;
        Data **weights;
        uint8_t *inputData;
        size_t inputStrideBytes;
        DataType inputDataType;
        float *outputData;
        int weightOffset;
        // Non-null only for gate/up tasks that can prepare their own
        // SwiGLU and converted down input within the same column partition.
        float *swigluOutput = nullptr;
        uint8_t *downInput = nullptr;
        DataType downInputType = DataType::BFLOAT16;
        int nid;
        int m, k, kPer;
        int rowsPerTask;
        int chunksPerExpert;
        // Native block-32 verification keeps both projections grouped by
        // expert. The inverse permutation addresses scores and output slots
        // without sorting, reducing or combining repeated routes.
        const int *routeSlots = nullptr;
        const float *routeScores = nullptr;
        float *routeOutput = nullptr;
        float swigluLimit = 0;
        bool useNvfp4FullBlocks;
        bool useNvfp4ScaleLookup;
        bool useNvfp4Avx2;

        NumasMoeGemmQueueContext(
            const std::vector<std::pair<int, float>> *experts,
            const std::vector<int> *expertOrder,
            Data **weights,
            uint8_t *inputData, size_t inputStrideBytes,
            DataType inputDataType, float *outputData,
            int weightOffset, int nid,
            int m, int k, int kPer, int rowsPerTask
        ) : experts(experts), expertOrder(expertOrder),
            groupedExperts(nullptr),
            weights(weights), inputData(inputData),
            inputStrideBytes(inputStrideBytes),
            inputDataType(inputDataType), outputData(outputData),
            weightOffset(weightOffset), nid(nid),
            m(m), k(k), kPer(kPer), rowsPerTask(rowsPerTask),
            chunksPerExpert(
                (kPer + rowsPerTask - 1) / rowsPerTask),
            // This removes bounds handling only when every activation block
            // is complete.  Keep the generic GEMM fallback on CPUs without
            // AVX512-BF16 and for every other dtype or shape.
            useNvfp4FullBlocks(
                GetCPUInstructInfo()->hasAVX512BF16 &&
                std::getenv(
                    "FASTLLM_DSV4_DISABLE_NUMAS_MOE_NVFP4_FULL_BLOCKS") ==
                nullptr),
            useNvfp4ScaleLookup(
                std::getenv(
                    "FASTLLM_DSV4_DISABLE_NUMAS_MOE_NVFP4_SCALE_LUT") ==
                nullptr),
            // Machines without AVX512-BF16 (Zen 2/3, older Xeon) fall back to
            // the AVX2 fused kernel, which still avoids the temporary BF16
            // tile that dominated the routed-expert decode there.
            useNvfp4Avx2(
                !GetCPUInstructInfo()->hasAVX512BF16 &&
                GetCPUInstructInfo()->hasAVX2 &&
                std::getenv(
                    "FASTLLM_DSV4_DISABLE_NUMAS_MOE_NVFP4_AVX2") == nullptr) {}

        NumasMoeGemmQueueContext(
            const std::vector<NumasMoeGroupedGemmExpert>
                *groupedExperts,
            Data **weights,
            uint8_t *inputData, size_t inputStrideBytes,
            DataType inputDataType, float *outputData,
            int weightOffset, int nid,
            int m, int k, int kPer, int rowsPerTask
        ) : NumasMoeGemmQueueContext(
                nullptr, nullptr, weights,
                inputData, inputStrideBytes, inputDataType, outputData,
                weightOffset, nid, m, k, kPer, rowsPerTask) {
            this->groupedExperts = groupedExperts;
        }

        int TaskCount() const {
            const int expertCount = groupedExperts == nullptr ?
                (int)experts->size() : (int)groupedExperts->size();
            return expertCount * chunksPerExpert;
        }
    };

    struct MultiThreadNumasMoeGemmQueueOp :
            MultiThreadBaseOp {
        NumasMoeGemmQueueContext *context;
        std::atomic<int> *next;
        int firstTask;
        NumasMoeGemmQueueContext *down = nullptr;
        VerifyPipeline *pipeline = nullptr;

        MultiThreadNumasMoeGemmQueueOp(
            NumasMoeGemmQueueContext *context,
            std::atomic<int> *next, int firstTask
        ) : context(context), next(next), firstTask(firstTask) {}

        void RunTask(int taskId);
        void Run() override;
    };

    void ScheduleNumasMoeGemmQueue(
        std::vector<NumasMoeGemmQueueContext> &contexts,
        const std::function<void()> *submitGpu = nullptr,
        std::vector<NumasMoeGemmQueueContext> *down = nullptr);
}
