#ifndef TENSOR_H
#define TENSOR_H

typedef struct 
{
    int batch;      // N: Number of images
    int channels;   // C: Number of channels
    int height;     // H: Height
    int width;      // W: Width

    float* data;
} Tensor;

Tensor tensor_create(int batch, int channels, int height, int width);

float tensor_get(const Tensor t, int n, int c, int h, int w);

void tensor_set(Tensor t, int n, int c, int h, int w, float value);

void tensor_fill(Tensor t, float value);

void tensor_randomize(Tensor t, float min, float max);

void tensor_free(Tensor* t);
#endif
