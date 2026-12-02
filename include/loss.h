#ifndef LOSS_H
#define LOSS_H

#include "matrix.h"

typedef float (*LossFunction)(Matrix prediction, Matrix target);

typedef Matrix (*LossDerivative)(Matrix prediction, Matrix target);

/* Mean Squared Error */
float mean_squared_error(Matrix prediction, Matrix target);

Matrix mean_squared_error_derivative(Matrix prediction, Matrix target);

/* Mean Absolute Error */
float mean_absolute_error(Matrix prediction, Matrix target);

Matrix mean_absolute_error_derivative(Matrix prediction, Matrix target);

#endif