#include <stdio.h>
#include <stdlib.h>

#include "mlp.h"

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

    MLP mlp = mlp_create(2);

    /* Hidden layer */

    mlp_add_layer(
        &mlp,
        mlp_layer_create_with_initializer(
            2,
            4,
            tanh_activation,
            tanh_derivative,
            xavier_uniform
        )
    );

    /* Output layer */

    mlp_add_layer(
        &mlp,
        mlp_layer_create_with_initializer(
            4,
            1,
            sigmoid,
            sigmoid_derivative,
            xavier_uniform
        )
    );

    /* Compile model */

    mlp_compile(
        &mlp,
        optimizer_sgd(0.1f),
        mean_squared_error,
        mean_squared_error_derivative
    );

    mlp_summary(&mlp);

    /* Evaluate before training */

    printf(
        "Initial loss: %f\n",
        mlp_evaluate(&mlp, inputs, targets)
    );

    /* Train model */

    mlp_fit(
        &mlp,
        inputs,
        targets,
        10000,
        1000
    );

    /* Evaluate after training */

    printf(
        "Final loss: %f\n",
        mlp_evaluate(&mlp, inputs, targets)
    );

    /* Test predictions */

    printf("\nXOR Predictions:\n");

    for (int i = 0; i < inputs.rows; i++)
    {
        Matrix input = matrix_get_row(inputs, i);

        Matrix prediction = mlp_forward(&mlp, input);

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

    mlp_free(&mlp);

    return 0;
}
