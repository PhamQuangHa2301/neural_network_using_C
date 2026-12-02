#include "activation.h"
#include <stdio.h>
#include <math.h>

float sigmoid(float x)
{
    return 1.0f / (1.0f + expf(-x));
}

float relu(float x)
{
    return (x > 0.0f) ? x : 0.0f;
}

float relu_derivative(float x)
{
    return (x > 0.0f) ? 1.0f : 0.0f;
}

float tanh_activation(float x)
{
    return tanhf(x);
}

float sigmoid_derivative(float x)
{
    float s = sigmoid(x);
    return (float)s * (1 - s);
}

float tanh_derivative(float x)
{
    float t = tanh_activation(x);
    return 1.0f - t * t;
}
