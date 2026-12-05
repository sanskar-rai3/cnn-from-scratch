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

#include "layer/pooling2d.h"
#include "error.h"

#include <limits.h>

#define CNN_SSIZE_MAX ((ssize_t)(SIZE_MAX >> 1))
#define CNN_SSIZE_MIN (-CNN_SSIZE_MAX - 1)

#define NEG_INF CNN_SSIZE_MIN
#define POS_INF CNN_SSIZE_MAX

Error pooling2d_init(Pooling2D *pooling2d_layer, const Pooling2DConfig *config) {
    if (!pooling2d_layer || !config)
        return ERROR_INVALID_ARG;
    
    pooling2d_layer->type           = config->type; 
    pooling2d_layer->pooling_height = config->pooling_height; 
    pooling2d_layer->pooling_width  = config->pooling_width; 
    pooling2d_layer->stride         = config->stride; 

    return ERROR_OK;
}

void pooling2d_destroy(Pooling2D *pooling2d_layer) {
    if (!pooling2d_layer)
        return;
    
    // Nothing to deallocate yet.
}

static Error pooling2d_max_(Tensor *output, Pooling2D *pooling2d_layer, const Tensor *input) {
    usize batch_size = input->shape[0];
    usize in_ch      = input->shape[1];
    usize in_height  = input->shape[2];
    usize in_width   = input->shape[3];

    usize pooling_height = pooling2d_layer->pooling_height;
    usize pooling_width = pooling2d_layer->pooling_width;
    usize stride  = pooling2d_layer->stride;

    usize out_height = (in_height - pooling_height) / stride + 1;
    usize out_width  = (out_height - pooling_height) / stride + 1;

    Error err = ERROR_OK;
    for (usize n = 0; n < batch_size; n++) {
        for (usize c = 0; c < in_ch; c++) {
            for (usize i = 0; i < out_height; i++) {
                for (usize j = 0; j < out_width; j++) {

                    float max_value = NEG_INF;

                    for (usize u = 0; u < pooling_height; u++) {
                        for (usize v = 0; v < pooling_width; v++) {

                            usize h = i * stride + u;
                            usize w = j * stride + v;

                            usize idx[] = {n, c, h, w};

                            float value;

                            err = tensor_get(&value, input, idx);
                            if (err != ERROR_OK)
                                return err;

                            if (value > max_value) {
                                max_value = value;
                            }
                        }
                    }

                    usize out_idx[] = {n, c, i, j};

                    err = tensor_set(output, out_idx, max_value);
                    if (err != ERROR_OK)
                        return err;
                }
            }
        }
    }

    return ERROR_OK;
}

static Error pooling2d_avg_(Tensor *output, Pooling2D *pooling2d_layer, const Tensor *input) {
    usize batch_size = input->shape[0];
    usize in_ch      = input->shape[1];
    usize in_height  = input->shape[2];
    usize in_width   = input->shape[3];

    usize pooling_height = pooling2d_layer->pooling_height;
    usize pooling_width = pooling2d_layer->pooling_width;
    usize stride  = pooling2d_layer->stride;

    usize out_height = (in_height - pooling_height) / stride + 1;
    usize out_width  = (out_height - pooling_height) / stride + 1;

    Error err = ERROR_OK;
    for (usize n = 0; n < batch_size; n++) {
        for (usize c = 0; c < in_ch; c++) {
            for (usize i = 0; i < out_height; i++) {
                for (usize j = 0; j < out_width; j++) {

                    float sum = 0.0f;
                    
                    for (usize u = 0; u < pooling_height; u++) {
                        for (usize v = 0; v < pooling_width; v++) {

                            usize h = i * stride + u;
                            usize w = j * stride + v;

                            usize idx[] = {n, c, h, w};

                            float value;

                            err = tensor_get(&value, input, idx);
                            if (err != ERROR_OK)
                                return err;

                            sum += value;
                        }
                    }

                    float avg = sum / (pooling_height * pooling_width);
                    
                    usize out_idx[] = {n, c, i, j};

                    err = tensor_set(output, out_idx, avg);
                    if (err != ERROR_OK)
                        return err;
                }
            }
        }
    }

    return ERROR_OK;
}

static Error pooling2d_min_(Tensor *output, Pooling2D *pooling2d_layer, const Tensor *input) {
    usize batch_size = input->shape[0];
    usize in_ch      = input->shape[1];
    usize in_height  = input->shape[2];
    usize in_width   = input->shape[3];

    usize pooling_height = pooling2d_layer->pooling_height;
    usize pooling_width = pooling2d_layer->pooling_width;
    usize stride  = pooling2d_layer->stride;

    usize out_height = (in_height - pooling_height) / stride + 1;
    usize out_width  = (out_height - pooling_height) / stride + 1;

    Error err = ERROR_OK;
    for (usize n = 0; n < batch_size; n++) {
        for (usize c = 0; c < in_ch; c++) {
            for (usize i = 0; i < out_height; i++) {
                for (usize j = 0; j < out_width; j++) {

                    float min_value = POS_INF;

                    for (usize u = 0; u < pooling_height; u++) {
                        for (usize v = 0; v < pooling_width; v++) {

                            usize h = i * stride + u;
                            usize w = j * stride + v;

                            usize idx[] = {n, c, h, w};

                            float value;

                            err = tensor_get(&value, input, idx);
                            if (err != ERROR_OK)
                                return err;

                            if (value < min_value) {
                                min_value = value;
                            }
                        }
                    }

                    usize out_idx[] = {n, c, i, j};

                    err = tensor_set(output, out_idx, min_value);
                    if (err != ERROR_OK)
                        return err;
                }
            }
        }
    }

    return ERROR_OK;
}

Error pooling2d_forward(Tensor *output, Pooling2D *pooling2d_layer, const Tensor *input) {
    if (!output || !pooling2d_layer || !input)
        return ERROR_INVALID_ARG;

    switch (pooling2d_layer->type) {
        case POOLING2D_MAX:
            return pooling2d_max_(output, pooling2d_layer, input);
            
        case POOLING2D_AVG:     
            return pooling2d_avg_(output, pooling2d_layer, input);
            
        case POOLING2D_MIN:     
            return pooling2d_min_(output, pooling2d_layer, input);
            
        default:
            return ERROR_UNKNOWN_TYPE;
    }
    
    return ERROR_OK;
}