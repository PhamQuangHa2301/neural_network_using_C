#include <stdio.h>
#include <stdlib.h>

#include "nn.h"

int main(void)
{
    srand(42);

    /* Create dataset */

    Matrix inputs = matrix_create(4, 2);
    Matrix targets = matrix_create(4, 1);

    float x[] = {
        0, 0,
        0, 1,
        1, 0,
        1, 1
    };

    float y[] = {
        0,
        1,
        1,
        0
    };

    for (int i = 0; i < 8; i++)
    {
        inputs.data[i] = x[i];
    }

    for (int i = 0; i < 4; i++)
    {
        targets.data[i] = y[i];
    }

    /* Create Neural Network */

    NeuralNetwork nn = nn_create(2);

    /* Hidden layer */

    nn_add_layer(
        &nn,
        layer_create_with_initializer(
            2,
            4,
            tanh_activation,
            tanh_derivative,
            xavier_uniform
        )
    );

    /* Output layer */

    nn_add_layer(
        &nn,
        layer_create_with_initializer(
            4,
            1,
            sigmoid,
            sigmoid_derivative,
            xavier_uniform
        )
    );

    /* Compile model */

    nn_compile(
        &nn,
        optimizer_sgd(0.1f),
        mean_squared_error,
        mean_squared_error_derivative
    );

    nn_summary(&nn);

    /* Evaluate before training */

    printf(
        "Initial loss: %f\n",
        nn_evaluate(&nn, inputs, targets)
    );

    /* Train model */

    nn_fit(
        &nn,
        inputs,
        targets,
        10000,
        1000
    );

    /* Evaluate after training */

    printf(
        "Final loss: %f\n",
        nn_evaluate(&nn, inputs, targets)
    );

    /* Test predictions */

    printf("\nXOR Predictions:\n");

    for (int i = 0; i < inputs.rows; i++)
    {
        Matrix input = matrix_get_row(inputs, i);

        Matrix prediction = nn_forward(&nn, input);

        float p = prediction.data[0];

        printf(
            "%.0f XOR %.0f = %.6f (Class: %d)\n",
            input.data[0],
            input.data[1],
            p,
            p >= 0.5f ? 1 : 0
        );
    }

    /* Free memory */

    matrix_free(&inputs);
    matrix_free(&targets);

    nn_free(&nn);

    return 0;
}
