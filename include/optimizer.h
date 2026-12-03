#ifndef OPTIMIZER_H
#define OPTIMIZER_H

#include "dense.h"

typedef enum
{
    OPTIMIZER_SGD
} OptimizerType;

typedef struct
{
    OptimizerType type;
    float learning_rate;

} Optimizer;

Optimizer optimizer_sgd(float learning_rate);

void mlp_optimizer_step(Optimizer* optimizer, DenseLayer* layer);

#endif
