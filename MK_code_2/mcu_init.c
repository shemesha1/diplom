#include "mcu_init.h"
#include <avr/io.h>

#define F_CPU 11059200UL

void GPIO_Init(void)
{
    DDRC  &= ~((1<<PC2)|(1<<PC3)|(1<<PC4)|(1<<PC5));
    PORTC |=  ((1<<PC2)|(1<<PC3)|(1<<PC4)|(1<<PC5));

    DDRD  |= (1<<PD1);
    PORTD |= (1<<PD0);

    DDRD  |= (1<<PD3);
    PORTD |= (1<<PD2);

    DDRD  |= (1<<PD4);
    PORTD &= ~(1<<PD4);

    DDRA = 0x00;
    PORTA = 0xFF;

    DDRB = 0x00;
    PORTB = 0xFF;
}

void USART0_Init(void)
{
	uint16_t ubrr = (F_CPU/16/115200UL) - 1;
	UBRR0H = (uint8_t)(ubrr >> 8);
	UBRR0L = (uint8_t)(ubrr & 0xFF);

	UCSR0B = (1<<RXEN0)|(1<<TXEN0)|(1<<RXCIE0);
	UCSR0C = (1<<UCSZ01)|(1<<UCSZ00);
}


void USART1_Init(void)
{
    uint16_t ubrr = (F_CPU/16/115200UL) - 1;

    UBRR1H = (uint8_t)(ubrr >> 8);
    UBRR1L = (uint8_t)(ubrr & 0xFF);

    UCSR1B = (1<<RXEN1)|(1<<RXCIE1)|(1<<UCSZ12);
    UCSR1C = (1<<UCSZ11)|(1<<UCSZ10);

    UCSR1A |= (1<<MPCM1);
}


void MCU_Init(void)
{
    GPIO_Init();
    USART0_Init();
    USART1_Init();
}
