#include "main.h"

volatile uint8_t rs485_cmd = 0;      // последняя полученная команда
volatile uint8_t rs485_addr = 0;     // адрес из пакета
volatile uint8_t rs485_flag = 0;     // флаг получения полного кадра

int main(void)
{
    MCU_Init();      
    sei();

    while (1)
    {
        if (rs485_flag)
        {
            rs485_flag = 0;

            if (rs485_cmd == CMD_REQ_ACCEL && rs485_addr == MODULE_ADDR)
            {
                // --- малый цикл ---
                float ax, ay, az;
                uint8_t ok = DMC5000_ReadAccel(&ax, &ay, &az);

                int16_t roll_cent = 0;
                int16_t pitch_cent = 0;

                if (ok)
                {
                    float roll_deg  = atan2f(ay, az) * 57.2957795f;
                    float pitch_deg = atan2f(-ax, sqrtf(ay*ay + az*az)) * 57.2957795f;

                    roll_cent  = (int16_t)(roll_deg  * 100.0f);
                    pitch_cent = (int16_t)(pitch_deg * 100.0f);
                }

                // статус = ok ? 1 : 0
                RS485_SendAngles(ok, roll_cent, pitch_cent);
            }
        }
    }
}