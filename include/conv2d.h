#ifndef CONV2D_H
#define CONV2D_H

#include "tensor.h"

typedef struct 
{
    int input_channels;
    int output_channels;
    int kernel_size;
    int stride;
    int padding;
    
    Tensor weights;
    Tensor biases;
    Tensor output;
} Conv2DLayer;

Conv2DLayer conv2d_create(
    int input_channels,
    int output_channels,
    int kernel_size,
    int stride,
    int padding
);

void conv2d_free(Conv2DLayer* layer);

void conv2d_forward(Conv2DLayer* layer, Tensor input);

#endif
