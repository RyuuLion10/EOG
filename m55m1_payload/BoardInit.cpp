/**************************************************************************//**
 * @file     BoardInit.cpp
 * @version  V1.00
 * @brief    Target board initialise function for EOG deployment
 ******************************************************************************/
#include "NuMicro.h"
#include "log_macros.h"

#if defined(ARM_NPU)
#include "ethosu_npu_init.h"
#endif

#define DESIGN_NAME "M55M1"
#define SENSOR_UART      UART2
#define SENSOR_UART_BAUD 115200U
#define WIFI_UART        UART8
#define WIFI_UART_BAUD   115200U

static void SYS_Init(void)
{
    CLK_EnableXtalRC(CLK_SRCCTL_HIRCEN_Msk);
    CLK_WaitClockReady(CLK_STATUS_HIRCSTB_Msk);

    CLK_EnableXtalRC(CLK_SRCCTL_HXTEN_Msk);
    CLK_WaitClockReady(CLK_STATUS_HXTSTB_Msk);

    CLK_SetBusClock(CLK_SCLKSEL_SCLKSEL_APLL0, CLK_APLLCTL_APLLSRC_HXT, FREQ_220MHZ);
    SystemCoreClockUpdate();

    CLK_EnableModuleClock(GPIOA_MODULE);
    CLK_EnableModuleClock(GPIOB_MODULE);
    CLK_EnableModuleClock(GPIOC_MODULE);
    CLK_EnableModuleClock(GPIOD_MODULE);
    CLK_EnableModuleClock(GPIOE_MODULE);
    CLK_EnableModuleClock(GPIOF_MODULE);
    CLK_EnableModuleClock(GPIOG_MODULE);
    CLK_EnableModuleClock(GPIOH_MODULE);
    CLK_EnableModuleClock(GPIOI_MODULE);
    CLK_EnableModuleClock(GPIOJ_MODULE);
    CLK_EnableModuleClock(UART2_MODULE);
    CLK_EnableModuleClock(UART8_MODULE);
    CLK_SetModuleClock(UART2_MODULE, CLK_UARTSEL0_UART2SEL_HXT, CLK_UARTDIV0_UART2DIV(1));
    CLK_SetModuleClock(UART8_MODULE, CLK_UARTSEL1_UART8SEL_HIRC, CLK_UARTDIV1_UART8DIV(1));
    SYS_ResetModule(SYS_UART8RST);

#if defined(ARM_NPU)
    CLK_EnableModuleClock(FMC0_MODULE);
    CLK_EnableModuleClock(NPU0_MODULE);
#endif

    SetDebugUartCLK();
    SetDebugUartMFP();

    //SET_UART1_RXD_PB2();
    //SET_UART1_TXD_PB3();
    SET_UART2_RXD_PB0();
    SET_UART2_TXD_PB1();
    SET_UART8_TXD_PJ0();
    SET_UART8_RXD_PJ1();
    SET_UART8_nCTS_PI14();
    SET_UART8_nRTS_PI15();

    GPIO_SetMode(PD, BIT2, GPIO_MODE_OUTPUT);
    PD2 = 1;
}

int BoardInit(void)
{
    SYS_UnlockReg();
    SYS_Init();
    InitDebugUart();
    UART_Open(SENSOR_UART, SENSOR_UART_BAUD);
    UART_Open(WIFI_UART, WIFI_UART_BAUD);
    SYS_LockReg();

    info("%s: complete\n", __FUNCTION__);
    info("Sensor UART: UART2 @ %u baud (PB0=RX, PB1=TX)\n", SENSOR_UART_BAUD);
    info("WiFi UART: UART8 @ %u baud (PJ0=TX, PJ1=RX, PD2=RST)\n", WIFI_UART_BAUD);

#if defined(ARM_NPU)
    int state = arm_ethosu_npu_init();
    if (state != 0)
    {
        return state;
    }
#endif

    info("Target system: %s\n", DESIGN_NAME);
    return 0;
}
