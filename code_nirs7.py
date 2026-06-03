import math
import matplotlib.pyplot as plt

class Kurs:

    # углы курса
    psi_dist = 0 # заданный курс
    psi_now = 0 # текущий угол курса

    # характеристики ПА
    Jy = 90 # момент инерции вокруг оси y
    L55 = 87 # присоединенный момент инерции
    Cwy1 = 75 # первый гидродинамический коэффициент
    Cwy2 = 7.4 # второй гидродинамический коэффициент
    Kdv = 20 # коэффициент усиления движительно-рулевого комплекса
    Tdv = 0.15 # постоянная времени движителей
    Umax = 10 # максимальное управляющее напряжение на движители
    h = 0.4
    M = 1.03 # Показатель колебательности

    # параметры расчета
    Upsi = 0 # управляющее напряжение на движители
    wy = 0 # угловая скорость по курсу
    dwy = 0 # угловое ускорение по курсу
    Mdy = 0 # момент движителей по курсу
    dMdy = 0 # производная момента движителей по курсу
    dpsi = 0 # производная по курсу
    K1 = 0 # первый коэффициент системы управления
    K2 = 0 # второй коэффициент системы управления
    dt = 0.05 # время между тактами расчета
    wy0 = 0
    Kc = 180/math.pi
    ksiw = math.sqrt(2)/2

    def __init__(self, l_K1, l_K2):

        self.K1 = l_K1
        self.K2 = l_K2

    def calc_model(self):

        # контур курса
        self.dwy = (self.Mdy-self.Cwy1*self.wy*math.fabs(self.wy)-self.Cwy2*self.wy)/(self.L55+self.Jy)
        self.dpsi = self.wy

        # движительно-рулевой комплекс
        self.dMdy = (self.Kdv*self.Upsi-self.Mdy)/self.Tdv

    def calc_psi(self, l_psi_dist, l_dt):

        # копируем заданные параметры в используемые переменные
        self.psi_dist = l_psi_dist
        self.dt = l_dt

        # рассчитываем управление
        self.Upsi = (self.psi_dist-self.psi_now)*self.K1* self.Kc-self.wy*self.K2* self.Kc
        # учитывем ограничение напряжения
        if self.Upsi>self.Umax:
            self.Upsi=self.Umax
        else:
            if self.Upsi<-self.Umax:
                self.Upsi=-self.Umax

        # интегрируем методом Рунге-Кутта 4-го порядка

        # первый проход
        self.calc_model()

        l_psi_now = self.psi_now
        l_wy = self.wy
        l_Mdy = self.Mdy

        l_dpsi = self.dpsi
        l_dwy = self.dwy
        l_dMdy = self.dMdy

        self.psi_now = l_psi_now+0.5*self.dt*self.dpsi
        self.wy = l_wy+0.5*self.dt*self.dwy
        self.Mdy = l_Mdy+0.5*self.dt*self.dMdy

        # второй проход
        self.calc_model()

        l_dpsi = l_dpsi+2.0*self.dpsi
        l_dwy = l_dwy+2.0*self.dwy
        l_dMdy = l_dMdy+2.0*self.dMdy

        self.psi_now = l_psi_now+0.5*self.dt*self.dpsi
        self.wy = l_wy+0.5*self.dt*self.dwy
        self.Mdy = l_Mdy+0.5*self.dt*self.dMdy

        # третий проход
        self.calc_model()

        l_dpsi = l_dpsi+2.0*self.dpsi
        l_dwy = l_dwy+2.0*self.dwy
        l_dMdy = l_dMdy+2.0*self.dMdy

        self.psi_now = l_psi_now+self.dt*self.dpsi
        self.wy = l_wy+self.dt*self.dwy
        self.Mdy = l_Mdy+self.dt*self.dMdy

        # четвертый проход
        self.calc_model()

        self.psi_now = l_psi_now+(self.dt/6.0)*(l_dpsi+self.dpsi)
        self.wy = l_wy+(self.dt/6.0)*(l_dwy+self.dwy)
        self.Mdy = l_Mdy+(self.dt/6.0)*(l_dMdy+self.dMdy)

        # возвращаем текущий угол курса в радианах
        return self.psi_now

# создаем объект класса
my_kurs = Kurs(0.5, 0.32)	
psi_calc = [0]  # значения курса
time_calc = [0]  # значения времеи

act_time = 0  # текущее время
act_dt = 0.05  # шаг расчетов
my_psi_dist = 1/57.3  # заданный курс в радианах

while act_time <= 30:
    # увеличиваем текущее время на такт
    act_time+=act_dt
    # записываем текущее время в список
    time_calc.append(act_time)
    # рассчитываем поворот курса ПА
    step_psi = my_kurs.calc_psi(my_psi_dist, act_dt)
    # записываем текущий курс
    psi_calc.append(step_psi*57.3)

# строим переходной процесс в контуре курса
plt.plot(time_calc,psi_calc)
plt.show()
