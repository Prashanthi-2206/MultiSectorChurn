
document.addEventListener("DOMContentLoaded", function () {

    console.log("Churn application JavaScript loaded!");

    const loader = document.getElementById("loadingOverlay");
    const forms = document.querySelectorAll("form");

    console.log("Forms found:", forms.length);
    console.log("Loader found:", !!loader);

    forms.forEach(function(form) {

        form.addEventListener("submit", function() {

            if (loader) {
                loader.style.display = "flex";
                console.log("AI loading animation started!");
            }

        });

    });

});
