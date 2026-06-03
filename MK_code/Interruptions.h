#ifndef INTERRUPTIONS_H_
#define INTERRUPTIONS_H_

#include <avr/io.h>
#include <avr/interrupt.h>

extern volatile uint8_t rs485_flag;
extern volatile uint8_t rs485_cmd;
extern volatile uint8_t rs485_addr;

extern volatile const uint8_t *tx_ptr;
extern volatile uint8_t tx_len;
extern volatile uint8_t tx_pos;

#endif