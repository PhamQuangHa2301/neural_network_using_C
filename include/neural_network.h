#ifndef NEURAL_NETWORK_H
#define NEURAL_NETWORK_H

#include "layer.h"
#include "loss.h"
#include "optimizer.h"

typedef struct
{
    int layer_count;
    int capacity;

    Layer* layers;

    LossFunction loss;
    LossDerivative loss_derivative;

    Optimizer optimizer;

} NeuralNetwork;

NeuralNetwork nn_create(int capacity);

void nn_add_layer(NeuralNetwork* nn, Layer layer);

Matrix nn_forward(NeuralNetwork* nn, Matrix input);

void nn_free(NeuralNetwork* nn);

void nn_summary(const NeuralNetwork* nn);

void nn_compile(NeuralNetwork* nn, Optimizer optimizer, LossFunction loss, LossDerivative loss_derivative);

void nn_backward(NeuralNetwork* nn, Matrix input, Matrix target);

void nn_update(NeuralNetwork* nn);

float nn_train_step(NeuralNetwork* nn, Matrix input, Matrix target);

void nn_fit(NeuralNetwork* nn, Matrix inputs, Matrix targets, int epochs, int verbose);

float nn_evaluate(NeuralNetwork* nn, Matrix inputs, Matrix targets);

float nn_accuracy(NeuralNetwork* nn , Matrix inputs, Matrix targets);

#endif