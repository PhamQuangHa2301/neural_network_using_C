#ifndef INITIALIZER_H
#define INITIALIZER_H

#include "matrix.h"

typedef void (*InitializerFunction)(Matrix weights);

void random_uniform(Matrix weights);
void xavier_uniform(Matrix weights);
void he_uniform(Matrix weights);

#endif