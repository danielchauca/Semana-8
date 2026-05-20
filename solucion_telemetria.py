import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import CubicSpline, interp1d

# =============================================================================
# 0. CONFIGURACIÓN DE DATOS (Telemetría Biomédica)
# =============================================================================
# Datos extraídos de la tabla de calibración
t_data = np.array([
    0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5,
    5.0, 5.5, 6.0, 6.5, 7.0, 7.5, 8.0, 8.5, 9.0, 9.5,
    10.0, 10.5, 11.0, 11.5, 12.0, 12.5, 13.0, 13.5, 14.0, 14.5, 15.0
])

V_data = np.array([
    4.8120, 4.2635, 3.7541, 3.2804, 2.8387, 2.4236, 2.0314, 1.6583, 1.3011, 1.2574,
    1.1460, 0.8624, 0.6048, 0.3720, 0.1672, -0.0186, -0.1805, -0.3142, -0.3148, -0.2769,
    -0.2100, 0.0483, 0.2931, 0.5185, 0.7214, 0.8982, 1.0456, 1.1618, 1.2465, 1.3001, 1.3228
])

print("=== PARTE 1: INTERPOLACIÓN CON SPLINE CÚBICO NATURAL ===")
# 1. Construcción del Spline Cúbico Natural (bc_type='natural')
spline_natural = CubicSpline(t_data, V_data, bc_type='natural')

# Puntos a estimar
t_eval = [4.3, 8.7]
V_spline = spline_natural(t_eval)

# 2. Interpolación Lineal Simple para comparación
interp_lineal = interp1d(t_data, V_data, kind='linear')
V_lineal = interp_lineal(t_eval)

for i, t in enumerate(t_eval):
    print(f"En t = {t} ms:")
    print(f"  - Estimación Spline Cúbico Natural: V({t}) = {V_spline[i]:.4f} V")
    print(f"  - Estimación Interpolación Lineal:  V({t}) = {V_lineal[i]:.4f} V")
    print(f"  - Diferencia: {abs(V_spline[i] - V_lineal[i]):.5f} V")
print("\nComparación cualitativa:")
print("El spline cúbico natural genera una curva suave y continua en su primera y segunda derivada,")
print("lo que modela mejor el comportamiento físico de un tejido y la inercia del sensor.")
print("La interpolación lineal produce 'picos' o cambios bruscos de pendiente en los nodos,")
print("lo que subestima o sobreestima el voltaje en zonas de alta curvatura (como en t = 4.3 ms).\n")


print("=== PARTE 2: DERIVACIÓN NUMÉRICA POR DIFERENCIAS CENTRADAS ===")
# Fórmula de diferencias centradas: f'(t) ≈ (f(t + h) - f(t - h)) / (2h)
# Como la tabla es equiespaciada, h = 0.5 ms
h = 0.5
t_deriv = [4.0, 8.0, 12.0]

for t in t_deriv:
    idx = np.where(t_data == t)[0][0]
    V_mas = V_data[idx + 1]  # V(t + h)
    V_menos = V_data[idx - 1] # V(t - h)
    
    dV_dt = (V_mas - V_menos) / (2 * h)
    
    # Interpretación física del signo
    if dV_dt > 0:
        interpretacion = "El voltaje está aumentando (Carga o repolarización celular/muscular)."
    else:
        interpretacion = "El voltaje está disminuyendo (Descarga o despolarización)."
        
    print(f"V'({t} ms) ≈ ({V_mas} - {V_menos}) / (2 * {h}) = {dV_dt:.4f} V/ms")
    print(f"  -> Interpretación: {interpretacion}\n")


print("=== PARTE 3: BÚSQUEDA DE RAÍCES POR BISECCIÓN ===")
# 1. Identificar intervalos con cruce por cero (V(t) cambia de signo)
print("Intervalos donde ocurre un cruce por cero (V(t) cambia de signo):")
intervalos_raiz = []
for i in range(len(V_data) - 1):
    if V_data[i] * V_data[i+1] < 0:
        intervalos_raiz.append((t_data[i], t_data[i+1]))
        print(f"  - Entre t = {t_data[i]} ms y t = {t_data[i+1]} ms")

# Tomamos el primer intervalo para aplicar bisección
a, b = intervalos_raiz[0]
print(f"\nAplicando bisección en el primer intervalo: [{a}, {b}]")

# Definimos la función del spline para evaluar puntos intermedios de forma precisa
def f(t):
    return spline_natural(t)

# Dos iteraciones manuales/reportadas
a_i, b_i = a, b
for iteracion in range(1, 3):
    m = (a_i + b_i) / 2
    f_m = f(m)
    print(f"Iteración {iteracion}: Intervalo = [{a_i:.4f}, {b_i:.4f}], Mitad m = {m:.4f}, f(m) = {f_m:.4f}")
    if f(a_i) * f_m < 0:
        b_i = m
    else:
        a_i = m
print(f"Intervalo reducido después de 2 iteraciones: [{a_i:.4f}, {b_i:.4f}]")

# Búsqueda completa hasta tolerancia de 10^-3 ms
a_i, b_i = a, b
tol = 1e-3
pasos = 0
while (b_i - a_i) / 2 > tol:
    m = (a_i + b_i) / 2
    if f(a_i) * f(m) < 0:
        b_i = m
    else:
        a_i = m
    pasos += 1

raiz_estimada = (a_i + b_i) / 2
print(f"\nRaíz estimada con tolerancia {tol}: t = {raiz_estimada:.4f} ms (Logrado en {pasos} iteraciones adicionales).")


# =============================================================================
# 4. VISUALIZACIÓN GRÁFICA (Opcional, pero excelente para tu documentación)
# =============================================================================
t_smooth = np.linspace(t_data[0], t_data[-1], 300)
plt.figure(figsize=(10, 6))
plt.plot(t_data, V_data, 'ro', label='Datos de Calibración')
plt.plot(t_smooth, spline_natural(t_smooth), 'b-', label='Spline Cúbico Natural')
plt.plot(t_smooth, interp_lineal(t_smooth), 'g--', alpha=0.6, label='Interpolación Lineal')
plt.axhline(0, color='black', linewidth=0.8, linestyle='--')

# Marcar puntos clave
plt.scatter(t_eval, V_spline, color='magenta', zorder=5, label='Puntos Evaluados (Parte 1)')
plt.axvline(raiz_estimada, color='darkorange', linestyle=':', label=f'Primera Raíz ≈ {raiz_estimada:.3f} ms')

plt.title('Procesamiento Numérico de Señal Telemetría Biomédica')
plt.xlabel('Tiempo (ms)')
plt.ylabel('Voltaje (V)')
plt.legend()
plt.grid(True)
plt.show()