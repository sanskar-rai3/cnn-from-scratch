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

Error pooling2d_forward(Tensor *output, Pooling2D *pooling2d_layer, const Tensor *input) {
    if (!output || !pooling2d_layer || !input)
        return ERROR_INVALID_ARG;
    
    return ERROR_OK;
}