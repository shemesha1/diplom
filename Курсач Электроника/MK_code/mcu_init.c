#include "mcu_init.h"

// Частота 11.0592 МГц
#define F_CPU 11059200UL

void GPIO_Init(void)
{
    // JTAG: PC2–PC5 → оставить как есть (входы)
    DDRC &= ~((1<<PC2)|(1<<PC3)|(1<<PC4)|(1<<PC5));
    PORTC |=  ((1<<PC2)|(1<<PC3)|(1<<PC4)|(1<<PC5));

    // USART0: PD0 (RX), PD1 (TX)
    DDRD |= (1<<PD1);
    PORTD |= (1<<PD0);   // подтяжка RX

    // USART1: PD2 (RX), PD3 (TX)
    DDRD |= (1<<PD3);
    PORTD |= (1<<PD2);

    // DE на PD4
    DDRD |= (1<<PD4);
    PORTD &= ~(1<<PD4); // DE=0 (приём)

    // Все остальные — входы + подтяжка
    DDRA = 0x00; PORTA = 0xFF;
    DDRB = 0x00; PORTB = 0xFF;
}

void USART0_Init(void)   // RS232 → DMC5000
{
    uint16_t ubrr = (F_CPU/16/115200UL) - 1;

    UBRR0H = (ubrr>>8);
    UBRR0L = ubrr;
    UCSR0B = (1<<TXEN0) | (1<<RXEN0);
    UCSR0C = (1<<UCSZ01)|(1<<UCSZ00);
}

void USART1_Init(void)   // RS485 → ведущий МК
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