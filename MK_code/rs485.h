#ifndef RS4
85_H_
#define RS485_H_

#include <avr/io.h>
#include "main.h"

void RS485_Send(const uint8_t *data, uint8_t len);
void RS485_SendAngles(uint8_t status, int16_t roll_cent, int16_t pitch_cent);

#endif