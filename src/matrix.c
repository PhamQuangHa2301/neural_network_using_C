#include "matrix.h"
#include <stdio.h>
#include <stdlib.h>
#include <assert.h>

Matrix matrix_create(int rows, int cols) 
{
    assert(rows > 0 && cols > 0);

    Matrix m;

    m.rows = rows;
    m.cols = cols;
    
    m.data = calloc(
        (size_t)rows * cols,
        sizeof(float)
    );

    if (m.data == NULL) 
    {
        fprintf(stderr, "Matrix allocation failed\n");
        exit(EXIT_FAILURE);
    }

    return m;
}

void matrix_free(Matrix* m) 
{
    free(m->data);

    m->data = NULL;
    m->rows = 0;
    m->cols = 0;
}

float matrix_get(Matrix m, int row , int col) 
{   
    assert(row >= 0 && row < m.rows);
    assert(col >= 0 && col < m.cols);

    return m.data[row * m.cols + col];
}

Matrix matrix_get_row(Matrix m, int row)
{
    assert(m.data != NULL);
    assert(row >= 0 && row < m.rows);

    Matrix c;

    c.rows = 1;
    c.cols = m.cols;
    c.data = m.data + row * m.cols;

    return c;
}

void matrix_set(Matrix m, int row, int col, float value)
{
    assert(row >= 0 && row < m.rows);
    assert(col >= 0 && col < m.cols);

    m.data[row * m.cols + col] = value;
}

void matrix_fill(Matrix m, float value)
{
    for (size_t i = 0; i < (size_t)m.cols * m.rows; i++) 
    {
        m.data[i] = value;
    }
}

void matrix_randomize(Matrix m, float min, float max)
{
    for (size_t i = 0; i < (size_t)m.cols * m.rows; i++) 
    {
        float random = (float)rand() / RAND_MAX;
        m.data[i] = min + random * (max - min);
    }
}

void matrix_print(Matrix m)
{
    for (int i = 0; i < m.rows; i++) {
        for (int j = 0; j < m.cols; j++) {
            printf("%8.4f ", matrix_get(m, i, j));
        }
        printf("\n");
    }
}


Matrix matrix_add(Matrix a, Matrix b)
{
    assert(a.rows == b.rows);
    assert(a.cols == b.cols);

    Matrix c = matrix_create(a.rows, a.cols);
    for (size_t i = 0; i < (size_t)a.rows * a.cols; i++)
    {
        c.data[i] = a.data[i] + b.data[i];
    }
    return c;
}

Matrix matrix_sub(Matrix a, Matrix b)
{
    assert(a.rows == b.rows);
    assert(a.cols == b.cols);

    Matrix c = matrix_create(a.rows, a.cols);
    for (size_t i = 0; i < (size_t)a.rows * a.cols; i++)
    {
        c.data[i] = a.data[i] - b.data[i];
    }
    return c;
}

Matrix matrix_mul(Matrix a, Matrix b)
{
    assert(a.cols == b.rows);
    
    Matrix c = matrix_create(a.rows, b.cols);
    for (int i = 0; i < c.rows; i++)
    {
        for (int j = 0; j < c.cols; j++)
        {
            float sum = 0;
            for (int k = 0; k < a.cols; k++)
            {
                sum += matrix_get(a, i, k) * matrix_get(b, k, j);
            }
            matrix_set(c, i, j, sum);
        }
    }
    return c;
}

Matrix matrix_hadamard(Matrix a, Matrix b)
{
    assert(a.rows == b.rows);
    assert(a.cols == b.cols);

    Matrix c = matrix_create(a.rows, a.cols);
    for (size_t i = 0; i < (size_t)a.rows * a.cols; i++)
    {
        c.data[i] = (float)a.data[i] * b.data[i];
    }
    return c;
}

Matrix matrix_transpose(Matrix m)
{
    Matrix c = matrix_create(m.cols, m.rows);
    for (int i = 0; i < m.rows; i++)
    {
        for (int j = 0; j < m.cols; j++)
        {
            matrix_set(c, j, i, matrix_get(m, i, j));
        }
    }
    return c;
}

Matrix matrix_scale(Matrix m, float scalar)
{
    Matrix result = matrix_create(m.rows, m.cols);
    for (size_t i = 0; i < (size_t)m.rows * m.cols; i++) {
        result.data[i] = m.data[i] * scalar;
    }
    return result;
}

Matrix matrix_apply(Matrix m, float (*func)(float))
{
    Matrix c = matrix_create(m.rows, m.cols);
    for (size_t i = 0; i < (size_t)m.rows * m.cols; i++) {
        c.data[i] = func(m.data[i]);
    }
    return c;
}
