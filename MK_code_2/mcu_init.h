#ifndef MCU_INIT_H_
#define MCU_INIT_H_

#include <avr/io.h>

void MCU_Init(void);

void GPIO_Init(void);
void USART0_Init(void);
void USART1_Init(void);
void Timer0_Init(void);

#endif
