import os

# Rutas configuradas para tu archivo:
ORIGEN = r"C:\Users\idiaj\Downloads\Fer257_g0_t0.nidq_Canal7.csv"
DESTINO = r"C:\Users\idiaj\Downloads\Fer257_g0_t0.nidq_Canal7_solo_senal.csv"

def extraer_columna_senal(archivo_entrada: str, archivo_salida: str):
    print(f"Procesando: {archivo_entrada} (~706 MB)...")
    
    with open(archivo_entrada, mode='r', encoding='utf-8') as f_in, \
         open(archivo_salida, mode='w', encoding='utf-8') as f_out:
        
        # Omitir la primera linea (header / encabezado)
        next(f_in, None)
        
        # Leemos y escribimos linea por linea
        for linea in f_in:
            # Dividimos solo en la primera coma: ['0.0001', '3240\n']
            partes = linea.split(',', 1)
            if len(partes) == 2:
                # Escribe directamente la segunda parte (ya incluye el salto de linea)
                f_out.write(partes[1])
            else:
                f_out.write(linea)

    tamano_mb = os.path.getsize(archivo_salida) / (1024 * 1024)
    print("Completado con exito!")
    print(f"Archivo guardado en: {archivo_salida} ({tamano_mb:.1f} MB)")

if __name__ == '__main__':
    extraer_columna_senal(ORIGEN, DESTINO)
