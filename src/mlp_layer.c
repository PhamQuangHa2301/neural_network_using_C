#include "mlp_layer.h"
#include "initializer.h"
#include <stddef.h>
#include <assert.h>

MLPLayer mlp_layer_create_with_initializer(
    int input_size,
    int output_size,
    ActivationFunction activation,
    ActivationFunction activation_derivative,
    InitializerFunction initializer
)
{
    assert(input_size > 0);
    assert(output_size > 0);
    assert(activation != NULL);
    assert(activation_derivative != NULL);
    assert(initializer != NULL);

    MLPLayer layer;
    layer.input_size = input_size;
    layer.output_size = output_size;
    layer.activation = activation;
    layer.activation_derivative = activation_derivative;

    layer.weights = matrix_create(input_size, output_size);
    layer.biases = matrix_create(1, output_size);
    layer.d_weights = matrix_create(input_size, output_size);
    layer.d_biases = matrix_create(1, output_size);
    initializer(layer.weights);
    matrix_fill(layer.biases, 0.0f);

    layer.z = (Matrix){0};
    layer.output = (Matrix){0};

    return layer;
}

MLPLayer mlp_layer_create(
    int input_size,
    int output_size,
    ActivationFunction activation,
    ActivationFunction activation_derivative
)
{
    return mlp_layer_create_with_initializer(
        input_size,
        output_size,
        activation,
        activation_derivative,
        xavier_uniform
    );
}

void mlp_layer_free(MLPLayer* layer)
{
    matrix_free(&layer->weights);
    matrix_free(&layer->biases);

    matrix_free(&layer->z);
    matrix_free(&layer->output);

    matrix_free(&layer->d_weights);
    matrix_free(&layer->d_biases);

    layer->input_size = 0;
    layer->output_size = 0;

    layer->activation = NULL;
    layer->activation_derivative = NULL;
}

void mlp_layer_forward(MLPLayer* layer, Matrix input)
{
    assert(input.cols == layer->input_size);
    assert(input.rows == 1);

    matrix_free(&layer->z);
    matrix_free(&layer->output);

    //Step 1: X * W
    Matrix xw = matrix_mul(input, layer->weights);

    //Step 2: Z = X * W + B;
    layer->z = matrix_add(xw, layer->biases);

    //Step 3: Activation;
    layer->output = matrix_apply(layer->z, layer->activation);

    matrix_free(&xw);
}

Matrix mlp_layer_backward(MLPLayer* layer, Matrix input, Matrix d_output)
{
    assert(layer != NULL);

    assert(input.rows == 1);
    assert(input.cols == layer->input_size);

    assert(d_output.rows == 1);
    assert(d_output.cols == layer->output_size);

    assert(layer->z.data != NULL);

    /* 1. dZ = dA * activation'(Z) */

    Matrix activation_grad = matrix_apply(
        layer->z,
        layer->activation_derivative
    );

    Matrix d_z = matrix_hadamard(
        d_output,
        activation_grad
    );

    /* 2. dW = X^T * dZ */

    Matrix input_transpose = matrix_transpose(input);

    Matrix d_weights = matrix_mul(
        input_transpose,
        d_z
    );

    matrix_free(&layer->d_weights);

    layer->d_weights = d_weights;

    /* 3. dB = dZ */

    for (int i = 0; i < layer->output_size; i++)
    {
        layer->d_biases.data[i] = d_z.data[i];
    }

    /* 4. dX = dZ * W^T */

    Matrix weights_transpose = matrix_transpose(
        layer->weights
    );

    Matrix d_input = matrix_mul(
        d_z,
        weights_transpose
    );

    matrix_free(&activation_grad);
    matrix_free(&input_transpose);
    matrix_free(&weights_transpose);
    matrix_free(&d_z);

    return d_input;
}
