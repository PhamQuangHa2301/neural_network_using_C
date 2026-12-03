#include "tensor.h"
#include <stdio.h>
#include <stdlib.h>
#include <assert.h>
#include <stdint.h>

Tensor tensor_create(int batch, int channels, int height, int width)
{
    if (batch <= 0 || channels <= 0 || height <= 0 || width <= 0)
    {
        fprintf(stderr, "Tensor dimensions must be positive\n");
        exit(EXIT_FAILURE);
    }

    if ((size_t)batch > SIZE_MAX / sizeof(float) / channels / height / width)
    {
        fprintf(stderr, "Tensor allocation size is too large\n");
        exit(EXIT_FAILURE);
    }

    size_t count = (size_t)batch * channels * height * width;

    Tensor t = 
    {
        .batch = batch,
        .channels = channels,
        .height = height,
        .width = width,
        .data = calloc(count, sizeof(float))
    };
    if (t.data == NULL)
    {
        fprintf(stderr, "Tensor allocation failed\n");
        exit(EXIT_FAILURE);
    }
    return t;
}

void tensor_free(Tensor* t)
{
    free(t->data);
    *t = (Tensor){0};
}

float tensor_get(const Tensor t, int n, int c, int h, int w)
{
    assert(n >= 0 && n < t.batch);
    assert(c >= 0 && c < t.channels);
    assert(h >= 0 && h < t.height);
    assert(w >= 0 && w < t.width);

    size_t pos = (((size_t)n * t.channels + c) * t.height + h) * t.width + w;

    return t.data[pos];
}

void tensor_set(Tensor t, int n, int c, int h, int w, float value)
{
    assert(n >= 0 && n < t.batch);
    assert(c >= 0 && c < t.channels);
    assert(h >= 0 && h < t.height);
    assert(w >= 0 && w < t.width);

    size_t pos = (((size_t)n * t.channels + c) * t.height + h) * t.width + w;

    t.data[pos] = value;
}

void tensor_fill(Tensor t, float value)
{
    size_t count = (size_t)t.batch * t.channels * t.height * t.width;
    for (size_t i = 0; i < count; i++)
    {
        t.data[i] = value;
    }
}

void tensor_randomize(Tensor t, float min, float max)
{
    assert(min <= max);
    size_t count = (size_t)t.batch * t.channels * t.height * t.width;
    for (size_t i = 0; i < count; i++)
    {
        float random = (float)rand() / (float)RAND_MAX;
        t.data[i] = min + random * (max - min);
    }
}