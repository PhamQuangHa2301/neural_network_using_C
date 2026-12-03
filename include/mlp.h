#ifndef MLP_H
#define MLP_H

#include "mlp_layer.h"
#include "loss.h"
#include "optimizer.h"

typedef struct
{
    int layer_count;
    int capacity;

    MLPLayer* layers;

    LossFunction loss;
    LossDerivative loss_derivative;

    Optimizer optimizer;

} MLP;

MLP mlp_create(int capacity);

void mlp_add_layer(MLP* mlp, MLPLayer layer);

Matrix mlp_forward(MLP* mlp, Matrix input);

void mlp_free(MLP* mlp);

void mlp_summary(const MLP* mlp);

void mlp_compile(MLP* mlp, Optimizer optimizer, LossFunction loss, LossDerivative loss_derivative);

void mlp_backward(MLP* mlp, Matrix input, Matrix target);

void mlp_update(MLP* mlp);

float mlp_train_step(MLP* mlp, Matrix input, Matrix target);

void mlp_fit(MLP* mlp, Matrix inputs, Matrix targets, int epochs, int verbose);

float mlp_evaluate(MLP* mlp, Matrix inputs, Matrix targets);

float mlp_accuracy(MLP* mlp, Matrix inputs, Matrix targets);

#endif
