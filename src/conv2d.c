#include "conv2d.h"
#include <stdio.h>
#include <stdlib.h>
#include <assert.h>
#include <stdint.h>
#include <math.h>
#include <limits.h>

Conv2DLayer conv2d_create(
    int input_channels,
    int output_channels,
    int kernel_size,
    int stride,
    int padding
)
{
    assert(
        input_channels > 0 &&
        output_channels > 0 &&
        kernel_size > 0 &&
        stride > 0 &&
        padding >= 0
    );

    Conv2DLayer layer = 
    {
        .input_channels = input_channels,
        .output_channels = output_channels,
        .kernel_size = kernel_size,
        .stride = stride,
        .padding = padding,

        .weights = tensor_create(output_channels, input_channels, kernel_size, kernel_size),
        .biases = tensor_create(1, output_channels, 1, 1),
        .output = {0}
    };
    float fan_in = (float)input_channels * kernel_size * kernel_size;
    float limit = sqrtf(6.0f / fan_in);

    tensor_randomize(layer.weights, -limit, limit);

    return layer;
}

void conv2d_free(Conv2DLayer* layer)
{
    assert(layer != NULL);
    tensor_free(&layer->weights);
    tensor_free(&layer->biases);
    tensor_free(&layer->output);
    *layer = (Conv2DLayer){0};
}

void conv2d_forward(Conv2DLayer* layer, Tensor input)
{
    assert(layer != NULL);
    assert(input.data != NULL);
    assert(input.channels == layer->input_channels);
    assert(input.height + 2LL * layer->padding >= layer->kernel_size);
    assert(input.width + 2LL * layer->padding >= layer->kernel_size);

    long long output_height = (input.height + 2LL * layer->padding - layer->kernel_size) / layer->stride + 1;
    long long output_width = (input.width + 2LL * layer->padding - layer->kernel_size) / layer->stride + 1;

    assert(output_height <= INT_MAX);
    assert(output_width <= INT_MAX);

    tensor_free(&layer->output);
    layer->output = tensor_create(input.batch, layer->output_channels, output_height, output_width);

    for (int n = 0; n < input.batch; n++)
    {
        for (int out = 0; out < layer->output_channels; out++)
        {
            for (int h = 0; h < output_height; h++)
            {
                for (int w = 0; w < output_width; w++)
                {
                    float sum = tensor_get(layer->biases, 0, out, 0, 0);
                    for (int in = 0; in < input.channels; in++)
                    {
                        for (int kh = 0; kh < layer->kernel_size; kh++)
                        {
                            for (int kw = 0; kw < layer->kernel_size; kw++)
                            {
                                long long ih = (long long)h * layer->stride - layer->padding + kh;
                                long long iw = (long long)w * layer->stride - layer->padding + kw;
                                if (ih < 0 || ih >= input.height || iw < 0 || iw >= input.width)
                                {
                                    continue;
                                }
                                float pixel = tensor_get(input, n, in, (int)ih, (int)iw);
                                float weight = tensor_get(layer->weights, out, in, kh, kw);

                                sum += pixel * weight;
                            }
                        }
                    }
                    tensor_set(layer->output, n, out, h, w, sum);
                }
            }
        }
    }
}
