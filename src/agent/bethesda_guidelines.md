# Guía de referencia: Sistema Bethesda 2014 y clases celulares SIPaKMeD

Documento de apoyo para el asistente clínico. Resume la terminología del Sistema Bethesda para informar citología cervicovaginal y su correspondencia orientativa con las cinco clases de células individuales del dataset SIPaKMeD con las que se entrenó el clasificador Xception. La correspondencia es orientativa: Bethesda se aplica a la lámina completa (extendido o base líquida) evaluada por un citotecnólogo o patólogo, mientras que el modelo clasifica una sola célula recortada.

## 1. Estructura del informe Bethesda

1. **Tipo de muestra:** convencional (Papanicolaou) o en base líquida.
2. **Calidad de la muestra:** satisfactoria o insatisfactoria para evaluación, indicando presencia o ausencia de componente endocervical o de la zona de transformación y factores que limitan la lectura (sangre, inflamación, desecación, escasa celularidad).
3. **Categorización general (opcional):** negativo para lesión intraepitelial o malignidad, otros hallazgos, o anormalidad de células epiteliales.
4. **Interpretación / resultado:** categoría específica (ver secciones 2 y 3).
5. **Pruebas complementarias y notas educativas:** por ejemplo, resultado de la prueba de VPH de alto riesgo y sugerencias generales de seguimiento.

## 2. Negativo para lesión intraepitelial o malignidad (NILM)

Incluye hallazgos no neoplásicos:
- **Variaciones celulares no neoplásicas:** metaplasia escamosa, cambios queratósicos, metaplasia tubaria, atrofia, cambios asociados al embarazo.
- **Cambios celulares reactivos:** asociados a inflamación o reparación, radiación o dispositivo intrauterino.
- **Organismos:** *Trichomonas vaginalis*, hongos compatibles con *Candida*, cambio de flora sugestivo de vaginosis bacteriana, bacterias compatibles con *Actinomyces*, cambios celulares compatibles con virus herpes simple, cambios compatibles con citomegalovirus.
- **Otros:** células endometriales en mujeres de 45 años o más.

## 3. Anormalidades de células epiteliales

### 3.1 Células escamosas
- **ASC-US (células escamosas atípicas de significado indeterminado):** cambios sugestivos de lesión intraepitelial escamosa de bajo grado, pero cualitativa o cuantitativamente insuficientes para una interpretación definitiva.
- **ASC-H (células escamosas atípicas, no se puede excluir HSIL):** cambios sugestivos de lesión de alto grado, frecuentemente en células pequeñas de tipo metaplásico inmaduro.
- **LSIL (lesión intraepitelial escamosa de bajo grado):** abarca el efecto citopático por VPH (coilocitosis) y la displasia leve / CIN 1. Las células son de tipo superficial o intermedio, con agrandamiento nuclear, hipercromasia, binucleación y, en los coilocitos, un halo perinuclear nítido con condensación periférica del citoplasma.
- **HSIL (lesión intraepitelial escamosa de alto grado):** displasia moderada y severa, carcinoma in situ, CIN 2 y CIN 3. Células más pequeñas e inmaduras (de tipo parabasal o metaplásico) con alta relación núcleo/citoplasma, cromatina gruesa y contorno nuclear irregular.
- **Carcinoma de células escamosas:** queratinizante o no queratinizante; puede mostrar células con queratinización anómala, formas bizarras y diátesis tumoral.

### 3.2 Células glandulares
- **AGC (células glandulares atípicas):** endocervicales, endometriales o sin otra especificación.
- **AGC, favorece neoplasia.**
- **Adenocarcinoma endocervical in situ (AIS).**
- **Adenocarcinoma:** endocervical, endometrial, extrauterino o sin otra especificación.

El clasificador no fue entrenado con células glandulares: cualquier sospecha glandular queda fuera de su alcance y debe evaluarla el citopatólogo.

## 4. Correspondencia orientativa SIPaKMeD → Bethesda

| Clase SIPaKMeD | Grupo en SIPaKMeD | Correlación Bethesda orientativa | Nivel de riesgo del sistema |
|---|---|---|---|
| Superficial-Intermediate | Normal | NILM. Células escamosas maduras de la capa superficial e intermedia, núcleo pequeño picnótico o vesicular, citoplasma amplio y poligonal. | NORMAL |
| Parabasal | Normal | NILM. Células escamosas inmaduras, redondeadas, con relación núcleo/citoplasma mayor. Predominan en atrofia (posmenopausia, posparto, uso prolongado de progestágenos). En atrofia pueden simular ASC-H o HSIL. | NORMAL_ATROPHIC |
| Metaplastic | Benigno | NILM (metaplasia escamosa). Células de la zona de transformación con citoplasma denso y prolongaciones. La metaplasia inmadura atípica es el principal diagnóstico diferencial de ASC-H. | BENIGN_REACTIVE |
| Koilocytotic | Anormal | LSIL (efecto citopático por VPH). Halo perinuclear claro, núcleo agrandado e hipercromático, binucleación frecuente. | HIGH_RISK_ABNORMAL |
| Dyskeratotic | Anormal | Queratinización prematura de células individuales, asociada a infección por VPH; habitualmente forma parte de LSIL, pero también se observa en HSIL y en carcinoma escamoso queratinizante. Citoplasma orangeófilo denso y núcleo picnótico. | HIGH_RISK_ABNORMAL |

## 5. Triaje operativo en este sistema

- **`requires_priority_review = true`** cuando la suma de probabilidades de Dyskeratotic y Koilocytotic es mayor o igual a 0.30, aunque la clase predicha sea benigna. El caso debe pasar a la cola de revisión prioritaria del citopatólogo.
- **Clase predicha anormal (Dyskeratotic o Koilocytotic):** revisión prioritaria de la lámina completa por citopatólogo para confirmar o descartar lesión intraepitelial y graduarla (LSIL frente a HSIL).
- **Clase predicha Metaplastic con probabilidad anormal relevante:** valorar la posibilidad de metaplasia inmadura atípica (diferencial con ASC-H).
- **Clase predicha Parabasal:** el médico debe considerar el contexto hormonal de la paciente (edad, posmenopausia), dato que este sistema no recibe. Si hay atipia, el patólogo puede valorar repetir la citología tras estrogenización según el protocolo local.
- **Clase predicha Superficial-Intermediate con alta confianza y probabilidad anormal baja:** flujo de lectura habitual, sin prioridad.
- **Baja confianza (clase predicha por debajo de 0.60):** el resultado es ambiguo; se recomienda lectura manual completa independientemente de la clase.

## 6. Conducta clínica posterior (solo orientación general)

La conducta ante un resultado anormal la decide el médico tratante con base en la citología confirmada por el patólogo, la prueba de VPH de alto riesgo, los antecedentes de la paciente y las guías vigentes (por ejemplo, las guías de manejo basadas en riesgo de la ASCCP 2019) o el protocolo nacional. Como referencia general: los resultados ASC-H y HSIL suelen derivarse a colposcopia; LSIL y ASC-US se manejan según el riesgo estimado y el resultado de VPH. El asistente no emite diagnósticos definitivos, no indica tratamientos ni fármacos y no sustituye la biopsia ni el informe del patólogo.

## 7. Limitaciones del clasificador

- Entrenado con imágenes de células individuales recortadas del dataset SIPaKMeD (4,049 células, 5 clases); no evalúa la lámina completa, la calidad de la muestra ni células glandulares.
- Rendimiento en el set de test de la versión desplegada: accuracy 0.87, recall de Dyskeratotic 0.85 y recall de Koilocytotic 0.80. La confusión más frecuente es Metaplastic clasificada como Koilocytotic.
- Las probabilidades son puntajes del modelo, no probabilidades clínicas calibradas de enfermedad.
- Todo resultado es una herramienta de apoyo al triaje y debe ser validado por un profesional.
