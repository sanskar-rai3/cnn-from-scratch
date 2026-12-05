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
#include "error.h"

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
    if (!conv2d_layer)
        return;
    
    tensor_destroy(&conv2d_layer->weights);
    tensor_destroy(&conv2d_layer->biases);
}

/*
 * A joke for absolutely no reason:
 * 
 * A programmer goes to buy some bread.
 * His wife says, "And while you're there, get a carton of eggs."
 *
 * He never returned.
 * 
 * Source: Don't know but definitely not by me.
 */

Error conv2d_forward(Tensor *output, Conv2D *conv2d_layer, const Tensor *input) {
    if (!output || !conv2d_layer || !input)
        return ERROR_INVALID_ARG;
    
    usize batch_size   = input->shape[0];
    usize in_ch        = input->shape[1];
    usize in_height    = input->shape[2];
    usize in_width     = input->shape[3];
    
    usize out_ch = conv2d_layer->weights.shape[0];
    usize kh     = conv2d_layer->weights.shape[2];
    usize kw     = conv2d_layer->weights.shape[3];
    
    usize out_height = in_height - kh + 1;
    usize out_width  = in_width - kw + 1;

    Error err = ERROR_OK;
    for (usize n = 0; n < batch_size; n++) {
        for (usize o = 0; o < out_ch; o++) {
            for (usize i = 0; i < out_height; i++) {
                for (usize j = 0; j < out_width; j++) {
                    
                    usize bias_idx[] = {o};
                    f32 sum;
                    
                    err = tensor_get(&sum, &conv2d_layer->biases, bias_idx);
                    if (err != ERROR_OK)
                        return err;
                    
                    for (usize c = 0; c < in_ch; c++) {
                        for (usize u = 0; u < kh; u++) {
                            for (usize v = 0; v < kw; v++) {
                                
                                usize input_idx[] = {
                                    n, c, i + u, j + v
                                };

                                usize weight_idx[] = {
                                    o, c, u, v
                                };

                                f32 input_val, weight_val;

                                err = tensor_get(&input_val, input, input_idx);
                                if (err != ERROR_OK)
                                    return err;

                                err = tensor_get(&weight_val, &conv2d_layer->weights, weight_idx);
                                if (err != ERROR_OK)
                                    return err;

                                sum += input_val * weight_val;
                            }
                        }
                    }                   

                    usize output_idx[] = {
                        n, o, i, j
                    };

                    err = tensor_set(output, output_idx, sum);
                    if (err != ERROR_OK)
                        return err;
                }
            }
        }
    }

    return ERROR_OK;
}