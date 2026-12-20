#include <cmath>
#include <algorithm>
#include <vector>
namespace fastllm {
    float yarn_find_correction_dim(int num_rotations, int dim, float base, int max_position_embeddings) {
        return (dim * log(max_position_embeddings / (num_rotations * 2 * M_PI))) / (2 * log(base));
    }
    
    void yarn_find_correction_range(int low_rot, int high_rot, int dim, float base, int max_position_embeddings, int &low, int &high) {
        low = (int)(floor(yarn_find_correction_dim(low_rot, dim, base, max_position_embeddings)) + 1e-5);
        high = (int)(ceil(yarn_find_correction_dim(high_rot, dim, base, max_position_embeddings)) + 1e-5);
        low = std::max(low, 0);
        high = std::min(high, dim - 1);
    }

    float yarn_get_mscale(float scale, float mscale) {
        if (scale <= 1) {
            return 1.0;
        }
        return 0.1 * mscale * log(scale) + 1.0;
    }

    std::vector <float> yarn_linear_ramp_mask(float min, float max, int dim) {
        max = std::max(min + 0.001f, max);
        std::vector <float> ret;
        for (int i = 0; i < dim; i++) {
            float x = (i - min) / (max - min);
            x = std::max(x, 0.0f);
            x = std::min(x, 1.0f);
            ret.push_back(x);
        }
        return ret;
    }
}
