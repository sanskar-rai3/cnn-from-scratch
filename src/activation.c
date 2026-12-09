/*
 * Convolutional Neural Network From Scratch in C
 *
 * Copyright (C) 2026 Sanskar Rai 
 *
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU General Public License for more details.
 *
 * You should have received a copy of the GNU General Public License
 * along with this program.  If not, see <http://www.gnu.org/licenses/>.
 */

#include "activation.h"

#include <math.h>

static const f32 LEAKY_RELU_ALPHA = 0.01f;

static void relu_(Tensor *output, const Tensor *input) {
    for (usize i = 0; i < input->size; i++) {
        output->data[i] = input->data[i] < 0.0f ? 0.0f : input->data[i];
    }
}

static void leaky_relu_(Tensor *output, const Tensor *input) {
    for (usize i = 0; i < input->size; i++) {
        output->data[i] = input->data[i] < 0.0f ? LEAKY_RELU_ALPHA * input->data[i] : input->data[i];
    }
}

static void tanh_(Tensor *output, const Tensor *input) {
    for (usize i = 0; i < input->size; i++) {
        output->data[i] = tanf(input->data[i]);
    }
}

static void sigmoid_(Tensor *output, const Tensor *input) {
    for (usize i = 0; i < input->size; i++) {
        output->data[i] = 1 / (1 + expf(-(input->data[i])));
    }
}

static void softmax_(Tensor *output, const Tensor *input) {
    f32 sum = 0;
    for (usize i = 0; i < input->size; i++) {
        output->data[i] = expf(input->data[i]);

        sum += input->data[i];
    }

    f32 inv_sum = 1.0f / (sum + 1e-7f); // Avoid div by zero

    for (usize i = 0; i < input->size; i++) {
        output->data[i] *= inv_sum;
    }
}

Error activation_forward(Tensor *output, const Tensor *input, ActivationType type) {
    if (!input || !output)
        return ERROR_INVALID_ARG;

    switch (type) {
        case ACT_RELU:
            relu_(output, input);
            break;

        case ACT_LEAKY_RELU:
            leaky_relu_(output, input);
            break;

        case ACT_TANH:
            tanh_(output, input);
            break;

        case ACT_SIGMOID:
            sigmoid_(output, input);
            break;

        case ACT_SOFTMAX:
            softmax_(output, input);
            break;

        case ACT_NONE:
            break;

        default:
            return ERROR_UNKNOWN_TYPE;
    }

    return ERROR_OK;
}