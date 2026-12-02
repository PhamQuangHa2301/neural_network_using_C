#include "loss.h"
#include <assert.h>
#include <math.h>
#include <stddef.h>

static size_t validate_loss(Matrix prediction, Matrix target)
{
    assert(prediction.rows == target.rows);
    assert(prediction.cols == target.cols);
    (void)target;

    size_t n = (size_t)prediction.rows * prediction.cols;
    assert(n > 0);
    return n;
}

float mean_squared_error(Matrix prediction, Matrix target)
{
    size_t n = validate_loss(prediction, target);
    float loss = 0.0f;
    for (size_t i = 0; i < n; i++)
    {
        float diff = prediction.data[i]
                   - target.data[i];

        loss += diff * diff;
    }
    return loss / n;
}

Matrix mean_squared_error_derivative(Matrix prediction, Matrix target)
{
    size_t n = validate_loss(prediction, target);

    Matrix grad = matrix_create(
        prediction.rows, prediction.cols
    );

    for (size_t i = 0; i < n; i++)
    {
        grad.data[i] =
            2.0f * (prediction.data[i] - target.data[i]) / n;
    }
    return grad;
}

float mean_absolute_error(Matrix prediction, Matrix target)
{
    size_t n = validate_loss(prediction, target);
    float loss = 0.0f;

    for (size_t i = 0; i < n; i++)
    {
        loss += fabsf(prediction.data[i] - target.data[i]);
    }
    return loss / n;
}

Matrix mean_absolute_error_derivative(Matrix prediction, Matrix target)
{
    size_t n = validate_loss(prediction, target);
    Matrix gradient = matrix_create(
        prediction.rows,
        prediction.cols
    );

    for (size_t i = 0; i < n; i++)
    {
        float diff = prediction.data[i] - target.data[i];

        if (diff > 0.0f)
            gradient.data[i] = 1.0f / n;
        else if (diff < 0.0f)
            gradient.data[i] = -1.0f / n;
        else
            gradient.data[i] = 0.0f;
    }

    return gradient;
}
