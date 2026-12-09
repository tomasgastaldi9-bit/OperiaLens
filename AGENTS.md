# Operia Lens

## Regla innegociable de persistencia

Esta regla es obligatoria para todos los agentes, sesiones y entornos de desarrollo de Operia Lens.

- Ninguna sesión se considera terminada hasta que sus cambios estén respaldados en GitHub.
- Realizar commits y push incrementales después de cada bloque funcional, sin esperar al final de la sesión.
- Después de cada push, verificar que el SHA del commit de la rama remota coincide con el del commit local que se quiso publicar.
- Respaldar los resultados experimentales y garantizar su reproducibilidad. Registrar el commit del código, la versión de los datos, la configuración, las dependencias, las semillas cuando correspondan y los comandos necesarios para reproducirlos.
- Antes de cada publicación, revisar los cambios y archivos que se enviarán a GitHub y excluir secretos y archivos privados.
- Si falla el push, informar explícitamente que los cambios no están respaldados en GitHub.
- Antes de renombrar el repositorio, cambiar de entorno o cerrar una sesión, verificar que no existan cambios pendientes de respaldo.
