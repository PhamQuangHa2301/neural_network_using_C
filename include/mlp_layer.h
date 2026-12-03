#ifndef MLP_LAYER_H
#define MLP_LAYER_H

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

} MLPLayer;

MLPLayer mlp_layer_create_with_initializer(
    int input_size,
    int output_size,
    ActivationFunction activation,
    ActivationFunction activation_derivative,
    InitializerFunction initializer
);

MLPLayer mlp_layer_create(
    int input_size,
    int output_size,
    ActivationFunction activation,
    ActivationFunction activation_derivative
);

void mlp_layer_free(MLPLayer* layer);

void mlp_layer_forward(MLPLayer* layer, Matrix input);

Matrix mlp_layer_backward(MLPLayer* layer, Matrix input, Matrix d_output);

#endif
