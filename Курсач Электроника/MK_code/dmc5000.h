#ifndef DMC5000_H_
#define DMC5000_H_

#include <avr/io.h>

float DMC5000_BytesToFloat(const uint8_t *b);
uint8_t DMC5000_ReadAccel(float *ax, float *ay, float *az);

#endif