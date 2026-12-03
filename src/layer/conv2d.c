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

#include "layer/conv2d.h"

Error conv2d_init(Conv2D *conv2d_layer, const Conv2DConfig *config) {
    if (!conv2d_layer || !config)
        return ERROR_INVALID_ARG;

    // conv2d_layer->stride  = config->stride;
    // conv2d_layer->padding = config->padding;

    usize weight_shape[] = {
        config->out_ch,
        config->in_ch,
        config->kernel_height,
        config->kernel_width
    };

    usize bias_shape[] = {
        config->out_ch
    };

    Error err = tensor_create(&conv2d_layer->weights, 4, weight_shape);
    if (err != ERROR_OK)
        goto cleanup;

    err = tensor_create(&conv2d_layer->biases, 1, bias_shape);
    if (err != ERROR_OK)
        goto cleanup;

    // Using He initialization for weights.
    usize fan_in = config->in_ch * config->kernel_height * config->kernel_width;
    err = tensor_he_uniform(&conv2d_layer->weights, fan_in);
    if (err != ERROR_OK)
        goto cleanup;
    
    // Initializing biases with 0.
    err = tensor_fill(&conv2d_layer->biases, 0.0f);
    if (err != ERROR_OK)
        goto cleanup;

    return ERROR_OK;

cleanup:
    tensor_destroy(&conv2d_layer->weights);
    tensor_destroy(&conv2d_layer->biases);

    return err;
}

void conv2d_destroy(Conv2D *conv2d_layer) {
    tensor_destroy(&conv2d_layer->weights);
    tensor_destroy(&conv2d_layer->biases);
}

Error conv2d_forward(Tensor *output, Conv2D *conv2d_layer, const Tensor *input) {
    if (!output || !conv2d_layer || !input)
        return ERROR_INVALID_ARG;

    

    return ERROR_OK;
}