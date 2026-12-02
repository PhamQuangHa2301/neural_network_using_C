#ifndef OPTIMIZER_H
#define OPTIMIZER_H

#include "layer.h"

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

void optimizer_step(Optimizer* optimizer, Layer* layer);

#endif