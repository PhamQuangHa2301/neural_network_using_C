#include "mlp.h"

#include <stdlib.h>
#include <stdio.h>
#include <assert.h>
#include <time.h>

static int row_argmax(Matrix row)
{
    int best = 0;
    for (int col = 1; col < row.cols; col++)
    {
        if (row.data[col] > row.data[best])
        {
            best = col;
        }
    }
    return best;
}

MLP mlp_create(int capacity)
{
    assert(capacity > 0);

    MLP mlp = {0};
    mlp.capacity = capacity;
    mlp.layer_count = 0;
    mlp.layers = calloc(capacity, sizeof(MLPLayer));
    if (mlp.layers == NULL)
    {
        fprintf(stderr, "NN allocation failed\n");
        exit(EXIT_FAILURE);
    }

    return mlp;
}

void mlp_add_layer(MLP* mlp, MLPLayer layer)
{
    assert(mlp != NULL);
    assert(mlp->layer_count < mlp->capacity);

    if (mlp->layer_count > 0)
    {
        MLPLayer* previous = &mlp->layers[mlp->layer_count - 1];

        assert(previous->output_size == layer.input_size);
    }
    mlp->layers[mlp->layer_count++] = layer;
}

Matrix mlp_forward(MLP* mlp, Matrix input)
{
    assert(mlp != NULL);
    assert(mlp->layer_count > 0);

    Matrix current = input;
    for (int i = 0; i < mlp->layer_count; i++)
    {
        mlp_layer_forward(&mlp->layers[i], current);
        current = mlp->layers[i].output;
    }
    return current;
}

void mlp_free(MLP* mlp)
{
    assert(mlp != NULL);
    for (int i = 0; i < mlp->layer_count; i++)
    {
        mlp_layer_free(&mlp->layers[i]);
    }
    free(mlp->layers);
    *mlp = (MLP){0};
}

void mlp_summary(const MLP* mlp)
{
    assert(mlp != NULL);

    size_t total_params = 0;
    printf("MLP Summary\n");
    printf("----------------------------------------\n");

    for (int i = 0; i < mlp->layer_count; i++)
    {
        const MLPLayer* layer = &mlp->layers[i];
        size_t weights =
            (size_t)layer->input_size * layer->output_size;
        size_t biases = layer->output_size;
        size_t params = weights + biases;
        total_params += params;
        printf(
            "Layer %d: %d -> %d | Params: %zu\n",
            i,
            layer->input_size,
            layer->output_size,
            params
        );
    }

    printf("----------------------------------------\n");
    printf("Total parameters: %zu\n", total_params);
}

void mlp_compile(MLP* mlp, Optimizer optimizer, LossFunction loss, LossDerivative loss_derivative)
{
    assert(mlp != NULL);
    assert(loss != NULL);
    assert(loss_derivative != NULL);
    assert(&optimizer != NULL);

    mlp->optimizer = optimizer;
    mlp->loss = loss;
    mlp->loss_derivative = loss_derivative;
}

void mlp_backward(MLP* mlp, Matrix input, Matrix target)
{
    assert(mlp != NULL);
    assert(mlp->layer_count > 0);
    assert(mlp->loss != NULL);

    Matrix prediction = mlp->layers[mlp->layer_count - 1].output;

    Matrix gradient = mlp->loss_derivative(prediction, target);
    for (int i = mlp->layer_count - 1; i >= 0; i--)
    {
        Matrix layer_input;

        if (i == 0)
        {
            layer_input = input;
        }
        else
        {
            layer_input = mlp->layers[i - 1].output;
        }

        Matrix d_input = mlp_layer_backward(&mlp->layers[i], layer_input, gradient);
        matrix_free(&gradient);
        gradient = d_input;
    }
    matrix_free(&gradient);
}

void mlp_update(MLP* mlp)
{
    assert(mlp != NULL);
    assert(mlp->optimizer.learning_rate > 0.0f);
    
    for (int i = 0; i < mlp->layer_count; i++)
    {
        mlp_optimizer_step(&mlp->optimizer, &mlp->layers[i]);
    }
}

float mlp_train_step(MLP* mlp, Matrix input, Matrix target)
{
    assert(mlp != NULL);
    assert(mlp->loss != NULL);
    assert(mlp->loss_derivative != NULL);

     /* Forward propagation */
    Matrix prediction = mlp_forward(mlp, input);
    /* Calculate loss */
    float loss = mlp->loss(prediction, target);
    /* Backpropagation */
    mlp_backward(mlp, input, target);
     /* Update weights and biases */
    mlp_update(mlp);

    return loss;
}

void mlp_fit(MLP* mlp, Matrix inputs, Matrix targets, int epochs, int verbose)
{
    assert(mlp != NULL);
    assert(mlp->layer_count > 0);
    assert(inputs.rows == targets.rows);
    assert(inputs.rows > 0);
    assert(epochs > 0);

    assert(inputs.cols == mlp->layers[0].input_size);
    assert(targets.cols == mlp->layers[mlp->layer_count - 1].output_size);

    int samples = inputs.rows;
    clock_t start_trainning = clock();
    clock_t start_verbose = clock();

    for (int epoch = 0; epoch < epochs; epoch++)
    {
        float total_loss = 0.0f;

        for (int i = 0; i < samples; i++)
        {
            Matrix input = matrix_get_row(inputs, i);
            Matrix target = matrix_get_row(targets, i);

            float loss = mlp_train_step(mlp, input, target);
            total_loss += loss;
        }

        float average_loss = total_loss / samples;

        if (verbose > 0 && ((epoch + 1) % verbose == 0) || epoch == 0 || epoch == epochs - 1)
        {
            clock_t end_verbose = clock();
            double verbose_sec = (double)(end_verbose - start_verbose) / CLOCKS_PER_SEC;
            printf("Epoch %d/%d - Loss: %.6f - Time per %d epochs: %.2f\n", epoch + 1, epochs, average_loss, verbose, verbose_sec);
            start_verbose = clock();
        }
    }
    clock_t end_trainning = clock();
    double trainning_time_sec = (double)(end_trainning - start_trainning) / CLOCKS_PER_SEC;
    printf("Total Training Time: %.2f\n", trainning_time_sec);
}

float mlp_evaluate(MLP* mlp, Matrix inputs, Matrix targets)
{
    assert(mlp != NULL);
    assert(mlp->loss != NULL);
    assert(inputs.rows == targets.rows);
    assert(inputs.rows > 0);

    float total_loss = 0.0f;
    
    for (int i = 0; i < inputs.rows; i++)
    {
        Matrix input = matrix_get_row(inputs, i);
        Matrix target = matrix_get_row(targets, i);

        Matrix prediction = mlp_forward(mlp, input);
        float loss = mlp->loss(prediction, target);
        total_loss += loss;
    }
    return total_loss / inputs.rows;
}

float mlp_accuracy(MLP* mlp, Matrix inputs, Matrix targets)
{
    assert(mlp != NULL);
    assert(mlp->layer_count > 0);
    assert(inputs.rows > 0 && inputs.rows == targets.rows);
    assert(inputs.cols == mlp->layers[0].input_size);
    assert(targets.cols > 1);
    assert(targets.cols == mlp->layers[mlp->layer_count - 1].output_size);

    int correct = 0;
    for (int i = 0; i < inputs.rows; i++)
    {
        Matrix input = matrix_get_row(inputs, i);
        Matrix target = matrix_get_row(targets, i);
        Matrix scores = mlp_forward(mlp, input);

        if (row_argmax(scores) == row_argmax(target))
        {
            correct++;
        }
    }

    return (float)correct / inputs.rows;
}
