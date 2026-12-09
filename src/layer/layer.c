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

#include "layer/layer.h"
#include "activation.h"
#include "layer/dense.h"
#include "layer/pooling2d.h"

Error layer_init(Layer *layer, const LayerConfig *config) {
    if (!layer || !config)
        return ERROR_INVALID_ARG;

    layer->layer_type      = config->layer_type;
    layer->activation_type = config->activation_type;

    Error err = ERROR_OK;
    switch (config->layer_type) {
        case LAYER_DENSE: {
            err = dense_init(&layer->dense_layer, &config->dense_config);
            if (err != ERROR_OK)
                return err;

            break;
        }

        case LAYER_CONVOLUTION2D: {
            err = conv2d_init(&layer->conv2d_layer, &config->conv2d_config);
            if (err != ERROR_OK)
                return err;

            break;
        }

        case LAYER_POOLING2D: {
            err = pooling2d_init(&layer->pooling2d_layer, &config->pooling2d_config);
            if (err != ERROR_OK)
                return err;

            break;
        }

        default:
            return ERROR_UNKNOWN_TYPE;
    };

    return ERROR_OK;
}

void layer_destroy(Layer *layer) {
    if (!layer)
        return;
    
    switch (layer->layer_type) {
        case LAYER_DENSE:
            dense_destroy(&layer->dense_layer);
            break;

        case LAYER_CONVOLUTION2D:
            conv2d_destroy(&layer->conv2d_layer);
            break;

        case LAYER_POOLING2D:
            pooling2d_destroy(&layer->pooling2d_layer);
            break;

        default:
    }    
}

Error layer_forward(Tensor *output, Layer *layer, const Tensor *input) {
    if (!output || !layer || !input)
        return ERROR_INVALID_ARG;

    Error err = ERROR_OK;
    switch (layer->layer_type) {
        case LAYER_DENSE: {
            err = dense_forward(output, &layer->dense_layer, input);
            if (err != ERROR_OK)
                return err;

            break;
        }

        case LAYER_CONVOLUTION2D: {
            err = conv2d_forward(output, &layer->conv2d_layer, input);
            if (err != ERROR_OK)
                return err;

            break;
        }

        case LAYER_POOLING2D: {
            err = pooling2d_forward(output, &layer->pooling2d_layer, input);
            if (err != ERROR_OK)
                return err;

            break;
        }

        default:
            return ERROR_UNKNOWN_TYPE;
    };
    
    err = activation_forward(output, output, layer->activation_type);
    if (err != ERROR_OK)
        return err;

    return ERROR_OK;
}