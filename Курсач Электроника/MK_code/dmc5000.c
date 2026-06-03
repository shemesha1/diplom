#include "dmc5000.h"

uint8_t DMC5000_ReadAccel(float *ax, float *ay, float *az)
{
    uint8_t b;

    // отправка запроса
    uint8_t req[5] = {0x77,0x04,0x00,0x5A,0x5E};
    for (uint8_t i=0;i<5;i++)
    {
        while (!(UCSR0A & (1<<UDRE0)));
        UDR0 = req[i];
    }

    // ждать старт 0x77
    uint16_t timeout = 60000;
    do {
        if (UCSR0A & (1<<RXC0))
        {
            b = UDR0;
            if (b == 0x77) break;
        }
    } while (--timeout);

    if (!timeout) return 0;

    // длина
    while (!(UCSR0A & (1<<RXC0)));
    uint8_t len = UDR0;

    uint8_t buf[20];
    for (uint8_t i=0;i<len+1;i++)
    {
        while (!(UCSR0A & (1<<RXC0)));
        buf[i] = UDR0;
    }

    // платитьoad
    *ax = DMC5000_BytesToFloat(&buf[2]);
    *ay = DMC5000_BytesToFloat(&buf[6]);
    *az = DMC5000_BytesToFloat(&buf[10]);

    return 1;
}

float DMC5000_BytesToFloat(const uint8_t *b)
{
    float f;
    uint8_t *p = (uint8_t*)&f;

    p[0]=b[0];
    p[1]=b[1];
    p[2]=b[2];
    p[3]=b[3];

    return f;
}