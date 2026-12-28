// FastNoise2 adapter for the single-octave Perlin benchmark.
#include <algorithm>
#include "FastNoise/FastNoise.h"
#include "FastSIMD/Utility/FeatureEnums.h"

static FastNoise::SmartNode<FastNoise::Perlin> g_node;

extern "C" {

bool fn2_init() {
    const auto level = std::min(FastSIMD::DetectCpuMaxFeatureSet(), FastSIMD::FeatureSet::AVX2);
    g_node = FastNoise::New<FastNoise::Perlin>(level);
    if (!g_node) return false;
    // The default scale of 100 would divide both input coordinates by 100.
    g_node->SetScale(1.0f);
    return true;
}

void fn2_gen(float* out, float xStart, float yStart, int xSize, int ySize,
             float frequency, int seed) {
    g_node->GenUniformGrid2D(out, xStart, yStart, xSize, ySize, frequency, frequency, seed);
}

int fn2_simd_level() {
    return static_cast<int>(g_node->GetActiveFeatureSet());
}

const char* fn2_simd_name() {
    return FastSIMD::GetFeatureSetString(g_node->GetActiveFeatureSet());
}

} // extern "C"
