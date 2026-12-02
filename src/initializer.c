#include "initializer.h"
#include <math.h>

void random_uniform(Matrix weights)
{
    matrix_randomize(weights, -1.0f, 1.0f);
}

void xavier_uniform(Matrix weights)
{
    int fan_in = weights.rows;
    int fan_out = weights.cols;

    float limit = sqrtf(
        6.0f / (fan_in + fan_out)
    );

    matrix_randomize(weights, -limit, limit);
}

void he_uniform(Matrix weights)
{
    int fan_in = weights.rows;

    float limit = sqrtf(6.0f / fan_in);

    matrix_randomize(weights, -limit, limit);
}