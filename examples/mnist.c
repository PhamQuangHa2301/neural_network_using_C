#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#include "mlp.h"

enum
{
    SIDE = 28,
    PIXELS = SIDE * SIDE,
    CLASSES = 10,
    HIDDEN_UNITS = 64,
    EPOCHS = 20,
    VERBOSE = 1,
    TRAIN_SAMPLES = 60000,
    TEST_SAMPLES = 10000
};

static uint32_t read_be32(const unsigned char bytes[4])
{
    return ((uint32_t)bytes[0] << 24) |
           ((uint32_t)bytes[1] << 16) |
           ((uint32_t)bytes[2] << 8) |
            (uint32_t)bytes[3];
}

static int load_dataset(const char *image_path, const char *label_path,
                        int samples, Matrix *inputs, Matrix *targets)
{
    FILE *images = fopen(image_path, "rb");
    if (images == NULL)
    {
        perror(image_path);
        return EXIT_FAILURE;
    }

    FILE *labels = fopen(label_path, "rb");
    if (labels == NULL)
    {
        perror(label_path);
        fclose(images);
        return EXIT_FAILURE;
    }

    unsigned char image_header[16];
    unsigned char label_header[8];
    if (fread(image_header, 1, sizeof image_header, images) != sizeof image_header ||
        fread(label_header, 1, sizeof label_header, labels) != sizeof label_header ||
        read_be32(image_header) != 2051 ||
        read_be32(label_header) != 2049 ||
        read_be32(image_header + 4) != (uint32_t)samples ||
        read_be32(label_header + 4) != (uint32_t)samples ||
        read_be32(image_header + 8) != SIDE ||
        read_be32(image_header + 12) != SIDE)
    {
        fprintf(stderr, "Invalid MNIST headers in %s and %s\n", image_path, label_path);
        fclose(labels);
        fclose(images);
        return EXIT_FAILURE;
    }

    *inputs = matrix_create(samples, PIXELS);
    *targets = matrix_create(samples, CLASSES);
    unsigned char pixels[PIXELS];

    for (int i = 0; i < samples; i++)
    {
        unsigned char label;
        if (fread(pixels, 1, sizeof pixels, images) != sizeof pixels ||
            fread(&label, 1, sizeof label, labels) != sizeof label ||
            label >= CLASSES)
        {
            fprintf(stderr, "Failed to read sample %d from %s and %s\n",
                    i + 1, image_path, label_path);
            matrix_free(inputs);
            matrix_free(targets);
            fclose(labels);
            fclose(images);
            return EXIT_FAILURE;
        }

        for (int p = 0; p < PIXELS; p++)
        {
            matrix_set(*inputs, i, p, pixels[p] / 255.0f);
        }
        matrix_set(*targets, i, label, 1.0f);
    }

    fclose(labels);
    fclose(images);
    return EXIT_SUCCESS;
}

int main(void)
{
    Matrix inputs;
    Matrix targets;
    if (load_dataset("data/MNIST/train-images.idx3-ubyte",
                     "data/MNIST/train-labels.idx1-ubyte",
                     TRAIN_SAMPLES, &inputs, &targets) != EXIT_SUCCESS)
    {
        return EXIT_FAILURE;
    }
    printf("Loaded %d training samples\n", TRAIN_SAMPLES);

    srand(42);
    MLP mlp = mlp_create(2);
    mlp_add_layer(&mlp, dense_create_with_initializer(
        PIXELS, HIDDEN_UNITS, relu, relu_derivative, he_uniform
    ));
    mlp_add_layer(&mlp, dense_create_with_initializer(
        HIDDEN_UNITS, CLASSES, sigmoid, sigmoid_derivative, xavier_uniform
    ));

    mlp_summary(&mlp);
    mlp_compile(&mlp, optimizer_sgd(0.1f),
               mean_squared_error, mean_squared_error_derivative);
    mlp_fit(&mlp, inputs, targets, EPOCHS, VERBOSE);
    matrix_free(&targets);
    matrix_free(&inputs);

    Matrix test_inputs;
    Matrix test_targets;
    if (load_dataset("data/MNIST/t10k-images.idx3-ubyte",
                     "data/MNIST/t10k-labels.idx1-ubyte",
                     TEST_SAMPLES, &test_inputs, &test_targets) != EXIT_SUCCESS)
    {
        mlp_free(&mlp);
        return EXIT_FAILURE;
    }
    printf("Loaded %d test samples\n", TEST_SAMPLES);

    float accuracy = mlp_accuracy(&mlp, test_inputs, test_targets);
    printf("Test accuracy: %.2f%%\n", accuracy * 100.0f);

    matrix_free(&test_targets);
    matrix_free(&test_inputs);
    mlp_free(&mlp);
    return EXIT_SUCCESS;
}
