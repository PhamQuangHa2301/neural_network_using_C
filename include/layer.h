#ifndef LAYER_H
#define LAYER_H

#include "matrix.h"
#include "activation.h"
#include "initializer.h"

typedef struct
{
    int input_size;
    int output_size;

    Matrix weights;
    Matrix biases;

    // Forward cache
    Matrix z;
    Matrix output;

    // Gradients
    Matrix d_weights;
    Matrix d_biases;

    ActivationFunction activation;
    ActivationFunction activation_derivative;

} Layer;

Layer layer_create_with_initializer(
    int input_size,
    int output_size,
    ActivationFunction activation,
    ActivationFunction activation_derivative,
    InitializerFunction initializer
);

Layer layer_create(
    int input_size,
    int output_size,
    ActivationFunction activation,
    ActivationFunction activation_derivative
);

void layer_free(Layer* layer);

void layer_forward(Layer* layer, Matrix input);

Matrix layer_backward(Layer* layer, Matrix input, Matrix d_output);

#endif
