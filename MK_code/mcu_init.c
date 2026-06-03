#include "mcu_init.h"

#define F_CPU 11059200UL

void GPIO_Init(void)
{
    DDRC &= ~((1<<PC2)|(1<<PC3)|(1<<PC4)|(1<<PC5));
    PORTC |=  ((1<<PC2)|(1<<PC3)|(1<<PC4)|(1<<PC5));

    DDRD |= (1<<PD1);
    PORTD |= (1<<PD0);


    DDRD |= (1<<PD3);
    PORTD |= (1<<PD2);


    DDRD |= (1<<PD4);
    PORTD &= ~(1<<PD4);


    DDRA = 0x00; PORTA = 0xFF;
    DDRB = 0x00; PORTB = 0xFF;
}

void USART0_Init(void)
{
    uint16_t ubrr = (F_CPU/16/115200UL) - 1;

    UBRR0H = (ubrr>>8);
    UBRR0L = ubrr;
    UCSR0B = (1<<TXEN0) | (1<<RXEN0);
    UCSR0C = (1<<UCSZ01)|(1<<UCSZ00);
}

void USART1_Init(void)
{
    uint16_t ubrr = (F_CPU/16/115200UL) - 1;

    UBRR1H = (ubrr>>8);
    UBRR1L = ubrr;
    UCSR1B = (1<<TXEN1)|(1<<RXEN1)|(1<<RXCIE1)|(1<<UDRIE1);
    UCSR1C = (1<<UCSZ11)|(1<<UCSZ10);
}

void MCU_Init(void)
{
    GPIO_Init();
    USART0_Init();
    USART1_Init();
}