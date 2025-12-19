#pip install opencv-python
#pip install openpyxl


import cv2
import numpy as np
import time
import json
import os
import pandas as pd
from datetime import datetime
import tkinter as tk
from tkinter import simpledialog, messagebox, ttk

# --- CONFIGURACIÓN GLOBAL ---
ARCHIVO_CALIBRACIONES = "calibraciones_goalball.json"
ARCHIVO_EXCEL = "registro_velocidades.xlsx"
ANCHO_REAL_METROS = 9.0
LARGO_REAL_METROS = 3.0

# --- GESTIÓN DE DATOS (JSON y EXCEL) ---
def cargar_calibraciones():
    if os.path.exists(ARCHIVO_CALIBRACIONES):
        with open(ARCHIVO_CALIBRACIONES, 'r') as f:
            return json.load(f)
    return {}

def guardar_calibracion_archivo(nombre, puntos):
    datos = cargar_calibraciones()
    datos[nombre] = puntos
    with open(ARCHIVO_CALIBRACIONES, 'w') as f:
        json.dump(datos, f)

def guardar_excel(datos_sesion):
    """
    datos_sesion: diccionario con {id, nombre, fecha, velocidad_media, top_5}
    """
    # Convertir la lista de top 5 a string para que entre en una celda
    top_5_str = ", ".join([f"{v:.2f}" for v in datos_sesion['top_5']])
    
    nuevo_registro = {
        "ID Deportista": datos_sesion['id'],
        "Nombre": datos_sesion['nombre'],
        "Fecha": datos_sesion['fecha'],
        "Hora": datos_sesion['hora'],
        "Velocidad Promedio Sesión (m/s)": round(datos_sesion['velocidad_media'], 2),
        "Mejores 5 Tiros (m/s)": top_5_str
    }
    
    df_nuevo = pd.DataFrame([nuevo_registro])
    
    if os.path.exists(ARCHIVO_EXCEL):
        try:
            df_existente = pd.read_excel(ARCHIVO_EXCEL)
            df_final = pd.concat([df_existente, df_nuevo], ignore_index=True)
        except:
            df_final = df_nuevo
    else:
        df_final = df_nuevo
        
    df_final.to_excel(ARCHIVO_EXCEL, index=False)
    print(f"Datos guardados en {ARCHIVO_EXCEL}")

def obtener_ids_existentes():
    if os.path.exists(ARCHIVO_EXCEL):
        try:
            df = pd.read_excel(ARCHIVO_EXCEL)
            # Retorna lista de strings "ID - Nombre"
            if 'ID Deportista' in df.columns and 'Nombre' in df.columns:
                unique_df = df[['ID Deportista', 'Nombre']].drop_duplicates()
                return [f"{row['ID Deportista']} - {row['Nombre']}" for index, row in unique_df.iterrows()]
        except:
            pass
    return []

# --- LÓGICA DE OPENCV ---

def ejecutar_medicion(modo, matriz_perspectiva, puntos_zona, datos_deportista=None):
    """
    modo: "JUEGO" o "EVALUACION"
    puntos_zona: Lista de las 4 coordenadas [(x,y)...] para dibujar el recuadro
    datos_deportista: dict {id, nombre}
    """
    cap = cv2.VideoCapture(0)
    
    # Variables de lógica
    posicion_anterior_metros = None
    tiempo_anterior = 0
    velocidades_tiro_actual = []
    en_tiro_activo = False
    
    # Historiales
    top_5_global = [] 
    tiros_sesion = [] 
    
    print(f"Iniciando MODO: {modo}. Presiona 'q' para salir/guardar.")

    while True:
        ret, frame = cap.read()
        if not ret: break

        # 1. PREPARACIÓN DEL LIENZO
        h, w = frame.shape[:2]
        ancho_panel = 300
        lienzo = np.zeros((h, w + ancho_panel, 3), dtype="uint8")
        
        # --- DIBUJAR ZONA CALIBRADA (NUEVO) ---
        if puntos_zona is not None:
            # Convertir puntos a formato numpy entero para polylines
            pts_poly = np.array(puntos_zona, np.int32)
            pts_poly = pts_poly.reshape((-1, 1, 2))
            
            # Dibujar el recuadro verde (grosor 2)
            cv2.polylines(frame, [pts_poly], True, (0, 255, 0), 2)
            
            # Opcional: Escribir "ZONA ACTIVA" en la esquina superior izquierda de la zona
            cv2.putText(frame, "ZONA ACTIVA", (pts_poly[0][0][0], pts_poly[0][0][1] - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        # --- PROCESAMIENTO DE VISIÓN ---
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        color_bajo = np.array([100, 150, 0])
        color_alto = np.array([140, 255, 255])
        mask = cv2.inRange(hsv, color_bajo, color_alto)
        mask = cv2.erode(mask, None, iterations=2)
        mask = cv2.dilate(mask, None, iterations=2)
        contours, _ = cv2.findContours(mask.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        pelota_en_area = False

        if len(contours) > 0:
            c = max(contours, key=cv2.contourArea)
            ((x, y), radius) = cv2.minEnclosingCircle(c)
            if radius > 10:
                punto_pantalla = np.array([[[x, y]]], dtype=np.float32)
                punto_real = cv2.perspectiveTransform(punto_pantalla, matriz_perspectiva)
                x_r, y_r = punto_real[0][0]
                
                if 0 <= x_r <= ANCHO_REAL_METROS and 0 <= y_r <= LARGO_REAL_METROS:
                    pelota_en_area = True
                    cv2.circle(frame, (int(x), int(y)), int(radius), (0, 255, 255), 2)
                    cv2.circle(frame, (int(x), int(y)), 2, (0, 0, 255), -1)
                    
                    pos_actual = np.array((x_r, y_r))
                    t_actual = time.time()
                    
                    if posicion_anterior_metros is not None:
                        dist = np.linalg.norm(pos_actual - posicion_anterior_metros)
                        dt = t_actual - tiempo_anterior
                        if dt > 0:
                            v = dist / dt
                            if 0.5 < v < 25: 
                                en_tiro_activo = True
                                velocidades_tiro_actual.append(v)
                                cv2.putText(frame, f"{v:.1f}", (int(x)+10, int(y)), 
                                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                    
                    posicion_anterior_metros = pos_actual
                    tiempo_anterior = t_actual
                else:
                    posicion_anterior_metros = None
            else:
                posicion_anterior_metros = None
        else:
            posicion_anterior_metros = None

        if en_tiro_activo and not pelota_en_area:
            if len(velocidades_tiro_actual) > 5:
                v_final = sum(velocidades_tiro_actual) / len(velocidades_tiro_actual)
                if modo == "JUEGO":
                    top_5_global.append(v_final)
                    top_5_global.sort(reverse=True)
                    top_5_global = top_5_global[:5]
                else:
                    tiros_sesion.append(v_final)
            velocidades_tiro_actual = []
            en_tiro_activo = False

        # --- CONSTRUCCIÓN DE PANEL LATERAL ---
        lienzo[0:h, 0:w] = frame # Aquí se copia el frame YA PINTADO con el recuadro verde
        
        x_panel = w + 20 
        
        if modo == "JUEGO":
            titulo = "MODO JUEGO"
            subtitulo = "TOP 5 DEL DIA"
            lista_mostrar = top_5_global
            color_titulo = (255, 200, 0)
        else:
            titulo = "EVALUACION"
            subtitulo = datos_deportista['nombre'][:15]
            lista_mostrar = sorted(tiros_sesion, reverse=True)[:5]
            color_titulo = (100, 255, 100)

        cv2.putText(lienzo, titulo, (x_panel, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color_titulo, 2)
        cv2.putText(lienzo, subtitulo, (x_panel, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
        cv2.line(lienzo, (x_panel, 80), (w + ancho_panel - 20, 80), (100, 100, 100), 1)

        y_txt = 120
        for i, val in enumerate(lista_mostrar):
            texto = f"{i+1}. {val:.2f} m/s"
            if i == 0:
                cv2.putText(lienzo, texto, (x_panel, y_txt), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
                y_txt += 40
            else:
                cv2.putText(lienzo, texto, (x_panel, y_txt), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1)
                y_txt += 35

        cv2.putText(lienzo, "Presiona 'Q' para salir", (x_panel, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (100, 100, 100), 1)

        cv2.imshow("Sistema Goalball", lienzo)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
            
    cap.release()
    cv2.destroyAllWindows()
    
    if modo == "EVALUACION" and len(tiros_sesion) > 0:
        promedio_total = sum(tiros_sesion) / len(tiros_sesion)
        top_5_sesion = sorted(tiros_sesion, reverse=True)[:5]
        datos_guardar = {
            "id": datos_deportista['id'],
            "nombre": datos_deportista['nombre'],
            "fecha": datetime.now().strftime("%Y-%m-%d"),
            "hora": datetime.now().strftime("%H:%M:%S"),
            "velocidad_media": promedio_total,
            "top_5": top_5_sesion
        }
        guardar_excel(datos_guardar)
        messagebox.showinfo("Éxito", "Sesión guardada en Excel correctamente.")
    elif modo == "EVALUACION":
        messagebox.showwarning("Atención", "No se detectaron tiros.")

def ejecutar_calibracion_nueva():
    cap = cv2.VideoCapture(0)
    pts = []
    
    def mouse_calib(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and len(pts) < 4:
            pts.append((x, y))
        elif event == cv2.EVENT_RBUTTONDOWN:
            pts.clear()

    cv2.namedWindow("Nueva Calibracion")
    cv2.setMouseCallback("Nueva Calibracion", mouse_calib)
    
    print("Marca los 4 puntos. Presiona ESPACIO para guardar.")
    
    while True:
        ret, frame = cap.read()
        if not ret: break
        
        # Dibujar LUPA (Zoom en la esquina superior derecha)
        # -- Código de lupa simplificado --
        # ... (Podemos añadir la lupa aquí si la necesitas, por ahora mantenemos simple)

        for i, p in enumerate(pts):
            cv2.circle(frame, p, 5, (0,0,255), -1)
            cv2.line(frame, pts[i-1], p, (0,255,0), 2) if i > 0 else None
        
        if len(pts) == 4:
            cv2.line(frame, pts[3], pts[0], (0,255,0), 2)
            cv2.putText(frame, "Presiona ESPACIO para guardar", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)
            
        cv2.imshow("Nueva Calibracion", frame)
        k = cv2.waitKey(1) & 0xFF
        
        if k == ord(' ') and len(pts) == 4:
            cap.release()
            cv2.destroyAllWindows()
            nombre = simpledialog.askstring("Guardar", "Nombre para esta configuración (ej: Cancha Central):")
            if nombre:
                guardar_calibracion_archivo(nombre, pts)
                return pts
            return None
        elif k == ord('q'):
            break
            
    cap.release()
    cv2.destroyAllWindows()
    return None

# --- INTERFAZ GRÁFICA (MENÚ PRINCIPAL) ---

class AppGoalball:
    def __init__(self, root):
        self.root = root
        self.root.title("Goalball Analytics V1.0")
        self.root.geometry("500x400")
        
        # Variable global de la calibración actual
        self.calibracion_actual = None
        self.matriz_actual = None
        
        # Título
        lbl = tk.Label(root, text="Sistema de Medición Goalball", font=("Arial", 16, "bold"))
        lbl.pack(pady=20)
        
        # Estado Calibración
        self.lbl_calib = tk.Label(root, text="Estado: NO CALIBRADO", fg="red", font=("Arial", 10))
        self.lbl_calib.pack(pady=5)

        # Botones Principales
        btn_frame = tk.Frame(root)
        btn_frame.pack(pady=20)
        
        tk.Button(btn_frame, text="1. MODO JUEGO", width=30, height=2, bg="#add8e6", 
                  command=self.modo_juego).pack(pady=5)
        
        tk.Button(btn_frame, text="2. MODO EVALUACIÓN", width=30, height=2, bg="#98fb98",
                  command=self.modo_evaluacion).pack(pady=5)
        
        tk.Button(btn_frame, text="3. MODO CALIBRACIÓN", width=30, height=2, bg="#ffcccb",
                  command=self.menu_calibracion).pack(pady=5)

    def verificar_calibracion(self):
        if self.matriz_actual is None:
            messagebox.showerror("Error", "Primero debes cargar o realizar una calibración.")
            return False
        return True

    def preparar_matriz(self, puntos):
        if puntos:
            # GUARDAMOS LOS PUNTOS AQUÍ
            self.calibracion_actual = puntos 
            
            src = np.float32(puntos)
            dst = np.float32([[0, LARGO_REAL_METROS], [ANCHO_REAL_METROS, LARGO_REAL_METROS], 
                              [ANCHO_REAL_METROS, 0], [0, 0]])
            self.matriz_actual = cv2.getPerspectiveTransform(src, dst)
            self.lbl_calib.config(text="Estado: CALIBRADO LISTO", fg="green")
            return True
        return False

    def modo_juego(self):
        if self.verificar_calibracion():
            # Pasamos self.calibracion_actual como tercer argumento
            ejecutar_medicion("JUEGO", self.matriz_actual, self.calibracion_actual)

    def modo_evaluacion(self):
        if not self.verificar_calibracion(): return
        
        # Ventana emergente para elegir deportista
        top = tk.Toplevel(self.root)
        top.title("Selección de Deportista")
        top.geometry("300x250")
        
        def iniciar_nuevo():
            id_dep = simpledialog.askstring("Nuevo", "ID del Deportista (ej: D01):")
            nombre = simpledialog.askstring("Nuevo", "Nombre Completo:")
            if id_dep and nombre:
                top.destroy()
                # Y aquí también
                ejecutar_medicion("EVALUACION", self.matriz_actual, self.calibracion_actual, {"id": id_dep, "nombre": nombre})

        def iniciar_existente():
            lista = obtener_ids_existentes()
            if not lista:
                messagebox.showinfo("Info", "No hay deportistas en la base de datos Excel.")
                return
            
            # Dropdown simple
            eleccion = tk.StringVar()
            combo = ttk.Combobox(top, textvariable=eleccion, values=lista)
            combo.pack(pady=10)
            
            def confirmar():
                val = combo.get()
                if val:
                    parts = val.split(" - ")
                    id_dep = parts[0]
                    nombre = parts[1]
                    top.destroy()
                    # Pasamos self.calibracion_actual aquí también
                    ejecutar_medicion("EVALUACION", self.matriz_actual, self.calibracion_actual, {"id": id_dep, "nombre": nombre})
            
            tk.Button(top, text="Confirmar", command=confirmar).pack(pady=5)

        tk.Label(top, text="Seleccione una opción:").pack(pady=10)
        tk.Button(top, text="Nuevo Deportista", command=iniciar_nuevo).pack(pady=5)
        tk.Button(top, text="Deportista Existente (de Excel)", command=iniciar_existente).pack(pady=5)

    def menu_calibracion(self):
        top = tk.Toplevel(self.root)
        top.title("Calibración")
        top.geometry("300x200")
        
        def cargar_existente():
            datos = cargar_calibraciones()
            if not datos:
                messagebox.showinfo("Info", "No hay calibraciones guardadas.")
                return
            
            nombres = list(datos.keys())
            
            # Ventana de selección
            sel_win = tk.Toplevel(top)
            lbl = tk.Label(sel_win, text="Elige configuración:")
            lbl.pack()
            combo = ttk.Combobox(sel_win, values=nombres)
            combo.pack()
            
            def confirmar_carga():
                nombre = combo.get()
                if nombre in datos:
                    self.preparar_matriz(datos[nombre])
                    messagebox.showinfo("Éxito", f"Cargada configuración: {nombre}")
                    sel_win.destroy()
                    top.destroy()
            
            tk.Button(sel_win, text="Cargar", command=confirmar_carga).pack()

        def crear_nueva():
            top.destroy() # Cerramos el menú para ir al video
            pts = ejecutar_calibracion_nueva()
            if pts:
                self.preparar_matriz(pts)

        tk.Button(top, text="Cargar Existente", command=cargar_existente).pack(pady=10)
        tk.Button(top, text="Grabar Nueva Calibración", command=crear_nueva).pack(pady=10)

if __name__ == "__main__":
    root = tk.Tk()
    app = AppGoalball(root)
    root.mainloop()