# async_live_panel.py

import omni.ui as ui
import omni.kit.app
import asyncio
import carb
import numpy as np
import logging

logger = logging.getLogger(__name__)


class AsyncLivePanel:
    """
    A UI panel that displays a live image feed and parameters asynchronously.
    """

    def __init__(self, window_title="Live Panel", width=350, height=450):
        self._window_title = window_title
        self._width = width
        self._height = height

        self._window = None
        self._image_provider = None
        self._image_update_queue = asyncio.Queue(
            maxsize=2
        )  # Queue for image data (bytes, w, h)
        self._image_processor_task = None

        # --- Parameter Models (Example) ---
        self._simulation_speed_model = ui.SimpleFloatModel(1.0)
        self._object_name_model = ui.SimpleStringModel("DefaultObject")
        self._enable_feature_model = ui.SimpleBoolModel(True)

        # Schedule UI build on main Kit thread
        omni.kit.app.get_app().get_update_event_stream().create_subscription_to_pop(
            self._build_ui_on_main_thread, name="BuildAsyncLivePanelUI"
        )
        logger.info(f"'{self._window_title}' panel initialization requested.")

    def _build_ui_on_main_thread(self, e: carb.events.IEvent = None):
        """Builds the UI elements. Must be called on the main Kit thread."""
        if self._window:
            logger.warn(f"'{self._window_title}' UI already built. Skipping.")
            return

        self._window = ui.Window(
            self._window_title, width=self._width, height=self._height
        )
        self._window.set_visibility_changed_fn(self._on_visibility_changed)  # Optional

        with self._window.frame:
            with ui.VStack(spacing=5, style={"margin": 10}):
                # --- Image Display Section ---
                with ui.CollapsableFrame(
                    "Camera Feed", collapsed=False, height=0
                ):  # height=0 to auto-size
                    with ui.VStack():
                        self._image_provider = ui.ByteImageProvider()
                        # Initial placeholder image (e.g., grey)
                        placeholder_img = np.full((128, 128, 3), 150, dtype=np.uint8)
                        self._image_provider.set_bytes_data(
                            placeholder_img.tobytes(), [128, 128]
                        )
                        ui.Image(
                            self._image_provider,
                            fill_policy=ui.ImageFillPolicy.PRESERVE_ASPECT_FIT,
                            alignment=ui.Alignment.CENTER,
                            height=240,  # Give a preferred height
                        )

                # --- Parameters Section ---
                with ui.CollapsableFrame("Simulation Parameters", collapsed=False):
                    with ui.VStack(spacing=5, height=0):
                        # Helper for creating labeled fields
                        def _build_param_row(label_text, model_instance):
                            with ui.HStack(height=22):
                                ui.Label(label_text, width=ui.Percent(40))
                                if isinstance(model_instance, ui.SimpleStringModel):
                                    ui.StringField(model_instance)
                                elif isinstance(model_instance, ui.SimpleFloatModel):
                                    ui.FloatField(model_instance, step=0.1)
                                elif isinstance(model_instance, ui.SimpleBoolModel):
                                    ui.CheckBox(model_instance)
                                # Add more types if needed (e.g., IntField)

                        _build_param_row("Sim Speed:", self._simulation_speed_model)
                        _build_param_row("Object Name:", self._object_name_model)
                        _build_param_row("Enable Feature:", self._enable_feature_model)

                        # Example Button that might trigger an async action
                        ui.Button(
                            "Apply Settings & Log",
                            clicked_fn=self._on_apply_settings_click,
                        )

                ui.Spacer()  # Pushes content upwards

        # Start the background task for processing image updates from the queue
        if not self._image_processor_task or self._image_processor_task.done():
            self._image_processor_task = asyncio.ensure_future(
                self._process_image_queue()
            )

        logger.info(
            f"'{self._window_title}' UI built and image processor started/checked."
        )

    async def _process_image_queue(self):
        """Continuously processes images from the queue and updates the UI provider."""
        logger.info(f"'{self._window_title}' image queue processor started.")
        while True:
            try:
                # Wait for an item from the queue
                image_bytes, width, height = await self._image_update_queue.get()

                if self._image_provider and self._window and self._window.visible:
                    # Schedule the actual UI update back to the main Kit thread
                    # This lambda captures the current image data for the update
                    def _update_provider_on_main_thread(
                        e=None, data=image_bytes, w=width, h=height
                    ):
                        if self._image_provider:  # Re-check in case it was destroyed
                            self._image_provider.set_bytes_data(data, [w, h])

                    omni.kit.app.get_app().get_update_event_stream().create_subscription_to_pop(
                        _update_provider_on_main_thread,
                        name="AsyncLivePanelImageUpdate",
                    )
                self._image_update_queue.task_done()
            except asyncio.CancelledError:
                logger.info(f"'{self._window_title}' image queue processor cancelled.")
                break
            except Exception as e:
                logger.error(
                    f"Error in '{self._window_title}' image queue processor: {e}"
                )
                await asyncio.sleep(0.1)  # Avoid fast error loop

    async def submit_image_data(self, image_bytes: bytes, width: int, height: int):
        """
        Asynchronously submits image data to the panel for display.
        This method is non-blocking.
        """
        if not self._window:  # UI not built yet
            logger.warn(f"'{self._window_title}' UI not ready, cannot submit image.")
            return
        try:
            # If queue is full, discard oldest item to make space for the new one
            # This prevents the simulation from blocking if the UI can't keep up
            if self._image_update_queue.full():
                try:
                    self._image_update_queue.get_nowait()
                    self._image_update_queue.task_done()  # Important!
                    logger.warn(
                        f"'{self._window_title}' image queue was full, discarded oldest item."
                    )
                except asyncio.QueueEmpty:
                    pass  # Should not happen if full() was true, but good to handle

            await self._image_update_queue.put((image_bytes, width, height))
        except Exception as e:
            logger.error(f"Error submitting image to '{self._window_title}' queue: {e}")

    # --- Parameter Accessors/Mutators (Examples) ---
    def get_simulation_speed(self) -> float:
        return self._simulation_speed_model.as_float

    def get_object_name(self) -> str:
        return self._object_name_model.as_string

    def is_feature_enabled(self) -> bool:
        return self._enable_feature_model.as_bool

    # --- UI Callbacks (Example) ---
    def _on_apply_settings_click(self):
        """Callback for the 'Apply Settings' button."""
        speed = self.get_simulation_speed()
        name = self.get_object_name()
        enabled = self.is_feature_enabled()
        logger.info(
            f"'{self._window_title}' Apply Settings clicked: Speed={speed:.2f}, Name='{name}', Enabled={enabled}"
        )
        # Here you could:
        # - Emit an event (carb.events)
        # - Call a registered callback into the simulation script
        # - If this needs to do long work, launch an asyncio task:
        #   asyncio.ensure_future(self._do_long_apply_work_async(speed, name, enabled))

    # async def _do_long_apply_work_async(self, speed, name, enabled):
    #     logger.info("Starting long apply work...")
    #     await asyncio.sleep(2) # Simulate work
    #     logger.info("Finished long apply work.")

    def _on_visibility_changed(self, visible: bool):
        logger.info(f"'{self._window_title}' visibility changed: {visible}")
        # You might want to pause/resume the image_processor_task if the window is hidden
        # to save resources, but for simplicity, we'll keep it running.

    def destroy(self):
        """Cleans up UI resources and tasks."""
        logger.info(f"Destroying '{self._window_title}' panel...")
        if self._image_processor_task:
            self._image_processor_task.cancel()
            self._image_processor_task = None

        if self._window:
            # Ensure destruction happens on the main thread
            def _destroy_window_on_main_thread(e=None):
                if self._window:
                    self._window.destroy()
                    self._window = None
                    self._image_provider = None  # Provider is owned by window/frame
                    logger.info(f"'{self._window_title}' window destroyed.")

            omni.kit.app.get_app().get_update_event_stream().create_subscription_to_pop(
                _destroy_window_on_main_thread, name="DestroyAsyncLivePanelWindow"
            )
        else:
            logger.info(f"'{self._window_title}' window was already None.")
