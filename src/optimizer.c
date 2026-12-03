#include "optimizer.h"
#include <stdlib.h>
#include <stdio.h>
#include <assert.h>
 
//Helper function
static void sgd_update(Matrix parameter, Matrix gradient, float learning_rate)
{
    assert(parameter.rows == gradient.rows);
    assert(parameter.cols == gradient.cols);
    assert(parameter.data != NULL);
    assert(gradient.data != NULL);

    size_t n = (size_t)parameter.rows * parameter.cols;
    for (size_t i = 0; i < n; i++)
    {
        parameter.data[i] -= gradient.data[i] * learning_rate;
    }
}

Optimizer optimizer_sgd(float learning_rate)
{   
    assert(learning_rate > 0.0f);
    
    Optimizer optimizer = {0};
    optimizer.type = OPTIMIZER_SGD;
    optimizer.learning_rate = learning_rate;

    return optimizer;
}

void mlp_optimizer_step(Optimizer* optimizer, DenseLayer* layer)
{
    assert(optimizer != NULL);
    assert(layer != NULL);

    switch (optimizer->type)
    {
        case OPTIMIZER_SGD:
        {
            sgd_update(layer->weights, layer->d_weights, optimizer->learning_rate);
            sgd_update(layer->biases, layer->d_biases, optimizer->learning_rate);
            break;
        }

        default:
        {
            assert(0 && "Unsupported optimizer");
            break;
        }
    }
}
