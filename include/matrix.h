#ifndef MATRIX
#define MATRIX
#ifndef MATRIX_H
#define MATRIX_H

typedef struct {
    int rows;
    int cols;
    float* data;
} Matrix;

/* Memory management */
Matrix matrix_create(int rows, int cols);
void matrix_free(Matrix* m);

/* Element access */
float matrix_get(Matrix m, int row, int col);
Matrix matrix_get_row(Matrix m, int row);
void matrix_set(Matrix m, int row, int col, float value);

/* Initialization */
void matrix_fill(Matrix m, float value);
void matrix_randomize(Matrix m, float min, float max);

/* Debug */
void matrix_print(Matrix m);

/* Matrix operations */
Matrix matrix_add(Matrix a, Matrix b);
Matrix matrix_sub(Matrix a, Matrix b);
Matrix matrix_mul(Matrix a, Matrix b);
Matrix matrix_hadamard(Matrix a, Matrix b);
Matrix matrix_transpose(Matrix m);
Matrix matrix_scale(Matrix m, float scalar);

/* Apply function */
Matrix matrix_apply(Matrix m, float (*func)(float));

#endif

#endif