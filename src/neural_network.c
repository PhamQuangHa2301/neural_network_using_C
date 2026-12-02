#include "neural_network.h"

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

NeuralNetwork nn_create(int capacity)
{
    assert(capacity > 0);

    NeuralNetwork nn = {0};
    nn.capacity = capacity;
    nn.layer_count = 0;
    nn.layers = calloc(capacity, sizeof(Layer));
    if (nn.layers == NULL)
    {
        fprintf(stderr, "NN allocation failed\n");
        exit(EXIT_FAILURE);
    }

    return nn;
}

void nn_add_layer(NeuralNetwork* nn, Layer layer)
{
    assert(nn != NULL);
    assert(nn->layer_count < nn->capacity);

    if (nn->layer_count > 0)
    {
        Layer* previous = &nn->layers[nn->layer_count - 1];

        assert(previous->output_size == layer.input_size);
    }
    nn->layers[nn->layer_count++] = layer;
}

Matrix nn_forward(NeuralNetwork* nn, Matrix input)
{
    assert(nn != NULL);
    assert(nn->layer_count > 0);

    Matrix current = input;
    for (int i = 0; i < nn->layer_count; i++)
    {
        layer_forward(&nn->layers[i], current);
        current = nn->layers[i].output;
    }
    return current;
}

void nn_free(NeuralNetwork* nn)
{
    assert(nn != NULL);
    for (int i = 0; i < nn->layer_count; i++)
    {
        layer_free(&nn->layers[i]);
    }
    free(nn->layers);
    *nn = (NeuralNetwork){0};
}

void nn_summary(const NeuralNetwork* nn)
{
    assert(nn != NULL);

    size_t total_params = 0;
    printf("Neural Network Summary\n");
    printf("----------------------------------------\n");

    for (int i = 0; i < nn->layer_count; i++)
    {
        const Layer* layer = &nn->layers[i];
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

void nn_compile(NeuralNetwork* nn, Optimizer optimizer, LossFunction loss, LossDerivative loss_derivative)
{
    assert(nn != NULL);
    assert(loss != NULL);
    assert(loss_derivative != NULL);
    assert(&optimizer != NULL);

    nn->optimizer = optimizer;
    nn->loss = loss;
    nn->loss_derivative = loss_derivative;
}

void nn_backward(NeuralNetwork* nn, Matrix input, Matrix target)
{
    assert(nn != NULL);
    assert(nn->layer_count > 0);
    assert(nn->loss != NULL);

    Matrix prediction = nn->layers[nn->layer_count - 1].output;

    Matrix gradient = nn->loss_derivative(prediction, target);
    for (int i = nn->layer_count - 1; i >= 0; i--)
    {
        Matrix layer_input;

        if (i == 0)
        {
            layer_input = input;
        }
        else
        {
            layer_input = nn->layers[i - 1].output;
        }

        Matrix d_input = layer_backward(&nn->layers[i], layer_input, gradient);
        matrix_free(&gradient);
        gradient = d_input;
    }
    matrix_free(&gradient);
}

void nn_update(NeuralNetwork* nn)
{
    assert(nn != NULL);
    assert(nn->optimizer.learning_rate > 0.0f);
    
    for (int i = 0; i < nn->layer_count; i++)
    {
        optimizer_step(&nn->optimizer, &nn->layers[i]);
    }
}

float nn_train_step(NeuralNetwork* nn, Matrix input, Matrix target)
{
    assert(nn != NULL);
    assert(nn->loss != NULL);
    assert(nn->loss_derivative != NULL);

     /* Forward propagation */
    Matrix prediction = nn_forward(nn, input);
    /* Calculate loss */
    float loss = nn->loss(prediction, target);
    /* Backpropagation */
    nn_backward(nn, input, target);
     /* Update weights and biases */
    nn_update(nn);

    return loss;
}

void nn_fit(NeuralNetwork* nn, Matrix inputs, Matrix targets, int epochs, int verbose)
{
    assert(nn != NULL);
    assert(nn->layer_count > 0);
    assert(inputs.rows == targets.rows);
    assert(inputs.rows > 0);
    assert(epochs > 0);

    assert(inputs.cols == nn->layers[0].input_size);
    assert(targets.cols == nn->layers[nn->layer_count - 1].output_size);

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

            float loss = nn_train_step(nn, input, target);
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

float nn_evaluate(NeuralNetwork* nn, Matrix inputs, Matrix targets)
{
    assert(nn != NULL);
    assert(nn->loss != NULL);
    assert(inputs.rows == targets.rows);
    assert(inputs.rows > 0);

    float total_loss = 0.0f;
    
    for (int i = 0; i < inputs.rows; i++)
    {
        Matrix input = matrix_get_row(inputs, i);
        Matrix target = matrix_get_row(targets, i);

        Matrix prediction = nn_forward(nn, input);
        float loss = nn->loss(prediction, target);
        total_loss += loss;
    }
    return total_loss / inputs.rows;
}

float nn_accuracy(NeuralNetwork* nn, Matrix inputs, Matrix targets)
{
    assert(nn != NULL);
    assert(nn->layer_count > 0);
    assert(inputs.rows > 0 && inputs.rows == targets.rows);
    assert(inputs.cols == nn->layers[0].input_size);
    assert(targets.cols > 1);
    assert(targets.cols == nn->layers[nn->layer_count - 1].output_size);

    int correct = 0;
    for (int i = 0; i < inputs.rows; i++)
    {
        Matrix input = matrix_get_row(inputs, i);
        Matrix target = matrix_get_row(targets, i);
        Matrix scores = nn_forward(nn, input);

        if (row_argmax(scores) == row_argmax(target))
        {
            correct++;
        }
    }

    return (float)correct / inputs.rows;
}
