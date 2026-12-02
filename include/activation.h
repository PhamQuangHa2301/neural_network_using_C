#ifndef ACTIVATION_H
#define ACTIVATION_H

typedef float (*ActivationFunction)(float x);

/* Activation functions */
float sigmoid(float x);
float relu(float x);
float tanh_activation(float x);

/* Derivatives */
float sigmoid_derivative(float x);
float relu_derivative(float x);
float tanh_derivative(float x);

#endif