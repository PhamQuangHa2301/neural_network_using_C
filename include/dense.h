#ifndef DENSE_H
#define DENSE_H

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

} DenseLayer;

DenseLayer dense_create_with_initializer(
    int input_size,
    int output_size,
    ActivationFunction activation,
    ActivationFunction activation_derivative,
    InitializerFunction initializer
);

DenseLayer dense_create(
    int input_size,
    int output_size,
    ActivationFunction activation,
    ActivationFunction activation_derivative
);

void dense_free(DenseLayer* layer);

void dense_forward(DenseLayer* layer, Matrix input);

Matrix dense_backward(DenseLayer* layer, Matrix input, Matrix d_output);

#endif
